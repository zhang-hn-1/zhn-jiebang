from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass
class CoulombCounter:
    capacity_ah: float
    coulombic_efficiency_charge: float = 1.0
    coulombic_efficiency_discharge: float = 1.0

    def run(self, time_s, current_a, initial_soc: float) -> np.ndarray:
        time_s = np.asarray(time_s, dtype=float)
        current_a = np.asarray(current_a, dtype=float)
        if len(time_s) != len(current_a):
            raise ValueError("time_s and current_a must have the same length")
        soc = np.empty_like(time_s, dtype=float)
        soc[0] = initial_soc
        for k in range(1, len(time_s)):
            dt = max(0.0, time_s[k] - time_s[k-1])
            eta = self.coulombic_efficiency_discharge if current_a[k] >= 0 else self.coulombic_efficiency_charge
            soc[k] = soc[k-1] - eta * current_a[k] * dt / (3600.0 * self.capacity_ah)
        return np.clip(soc, 0.0, 1.0)

class GITTR0Lookup:
    def __init__(self, pulses: pd.DataFrame):
        valid = pulses.dropna(subset=["soc_start", "r0_ohm"]).sort_values("soc_start")
        if len(valid) < 2:
            raise ValueError("At least two valid GITT pulses are required")
        self.soc = valid["soc_start"].to_numpy(float)
        self.r0 = valid["r0_ohm"].to_numpy(float)

    def __call__(self, soc):
        return np.interp(np.asarray(soc, dtype=float), self.soc, self.r0, left=self.r0[0], right=self.r0[-1])

class FirstOrderECMEKF:
    """Minimal 1-RC ECM EKF for integration tests and baseline extension.

    Sign convention: positive current means discharge.
    State: [SOC, polarization_voltage].
    Terminal voltage: OCV(SOC) - I*R0 - V1.
    """
    def __init__(self, capacity_ah: float, ocv_soc: np.ndarray, ocv_v: np.ndarray,
                 r0_ohm: float = 0.002, r1_ohm: float = 0.002, c1_f: float = 5000.0,
                 process_noise=(1e-8, 1e-6), voltage_noise: float = 1e-4):
        order = np.argsort(ocv_soc)
        self.capacity_ah = float(capacity_ah)
        self.ocv_soc = np.asarray(ocv_soc, float)[order]
        self.ocv_v = np.asarray(ocv_v, float)[order]
        self.r0 = float(r0_ohm)
        self.r1 = float(r1_ohm)
        self.c1 = float(c1_f)
        self.Q = np.diag(process_noise)
        self.R = float(voltage_noise)
        self.x = np.array([0.5, 0.0], dtype=float)
        self.P = np.diag([1e-2, 1e-3])

    def initialize(self, soc: float, polarization_v: float = 0.0):
        self.x[:] = [np.clip(soc, 0, 1), polarization_v]

    def _ocv(self, soc: float) -> float:
        return float(np.interp(soc, self.ocv_soc, self.ocv_v))

    def _docv(self, soc: float, eps: float = 1e-4) -> float:
        lo, hi = max(0.0, soc-eps), min(1.0, soc+eps)
        return (self._ocv(hi) - self._ocv(lo)) / max(hi-lo, 1e-9)

    def step(self, current_a: float, voltage_v: float, dt_s: float) -> tuple[float, float]:
        dt_s = max(float(dt_s), 0.0)
        a = np.exp(-dt_s / max(self.r1 * self.c1, 1e-9))
        A = np.array([[1.0, 0.0], [0.0, a]])
        b = np.array([-dt_s * current_a / (3600.0 * self.capacity_ah), self.r1 * (1-a) * current_a])
        x_pred = A @ self.x + b
        x_pred[0] = np.clip(x_pred[0], 0.0, 1.0)
        P_pred = A @ self.P @ A.T + self.Q
        predicted_voltage = self._ocv(x_pred[0]) - self.r0 * current_a - x_pred[1]
        H = np.array([[self._docv(x_pred[0]), -1.0]])
        innovation = voltage_v - predicted_voltage
        S = float(H @ P_pred @ H.T + self.R)
        K = (P_pred @ H.T / S).reshape(2)
        self.x = x_pred + K * innovation
        self.x[0] = np.clip(self.x[0], 0.0, 1.0)
        self.P = (np.eye(2) - np.outer(K, H.reshape(2))) @ P_pred
        return float(self.x[0]), float(innovation)
