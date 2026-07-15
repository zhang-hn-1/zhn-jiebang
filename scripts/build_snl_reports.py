#!/usr/bin/env python3
"""Build reproducible CSV/JSON/Markdown reports and figures from processed SNL files."""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def source_metadata(path: Path) -> dict[str, object]:
    name = path.name.replace('_unified.csv', '')
    match = re.match(r'(LFP)_(\d+)', name)
    temp = re.search(r'_(5|15|25|35|45)C(?:_|$)', name)
    if '_Abuse' in name:
        test_type = 'abuse'
    elif '_Reg' in name:
        test_type = 'cycle_regular'
    elif '_Mod' in name:
        test_type = 'cycle_modified'
    elif '_Cycling' in name:
        test_type = 'eis_cycled'
    elif '_Pristine' in name:
        test_type = 'eis_pristine'
    else:
        test_type = 'unknown'
    return {
        'file_name': path.name,
        'cell_id': f'{match.group(1)}_{match.group(2)}' if match else '',
        'temperature_c': int(temp.group(1)) if temp else np.nan,
        'test_type': test_type,
    }


def build_reports(project_root: Path) -> None:
    processed_root = project_root / 'data' / 'processed' / 'snl'
    results_root = project_root / 'results'
    figures_root = project_root / 'figures' / 'run_outputs'
    pack_root = project_root / 'figure_pack_week2' / 'run_outputs'
    results_root.mkdir(parents=True, exist_ok=True)
    figures_root.mkdir(parents=True, exist_ok=True)
    pack_root.mkdir(parents=True, exist_ok=True)

    index_path = processed_root / 'processed_index.csv'
    index = pd.read_csv(index_path)
    processed_files = [project_root / Path(p) for p in index.loc[index['status'].eq('processed'), 'processed_file']]

    file_rows: list[dict[str, object]] = []
    cycle_parts: list[pd.DataFrame] = []
    eis_rows: list[dict[str, object]] = []
    qc_rows: list[dict[str, object]] = []

    for path in processed_files:
        frame = pd.read_csv(path, low_memory=False)
        meta = source_metadata(path)
        record_type = str(frame['record_type'].dropna().iloc[0]) if not frame['record_type'].dropna().empty else ''

        file_row = {
            **meta,
            'record_type': record_type,
            'rows': len(frame),
            'cycles': int(frame['cycle_index'].nunique(dropna=True)) if 'cycle_index' in frame else 0,
            'duration_s': safe_float(frame['timestamp_s'].max() - frame['timestamp_s'].min()) if 'timestamp_s' in frame else np.nan,
            'min_voltage_v': safe_float(frame['voltage_v'].min()) if 'voltage_v' in frame else np.nan,
            'max_voltage_v': safe_float(frame['voltage_v'].max()) if 'voltage_v' in frame else np.nan,
            'min_current_a': safe_float(frame['current_a'].min()) if 'current_a' in frame else np.nan,
            'max_current_a': safe_float(frame['current_a'].max()) if 'current_a' in frame else np.nan,
            'max_charge_capacity_ah': safe_float(frame['charge_capacity_ah'].max()) if 'charge_capacity_ah' in frame else np.nan,
            'max_discharge_capacity_ah': safe_float(frame['discharge_capacity_ah'].max()) if 'discharge_capacity_ah' in frame else np.nan,
            'mean_temperature_c': safe_float(frame['temperature_c'].mean()) if 'temperature_c' in frame else np.nan,
            'max_temperature_c': safe_float(frame['temperature_max_c'].max()) if 'temperature_max_c' in frame else np.nan,
            'min_frequency_hz': safe_float(frame['frequency_hz'].min()) if 'frequency_hz' in frame else np.nan,
            'max_frequency_hz': safe_float(frame['frequency_hz'].max()) if 'frequency_hz' in frame else np.nan,
            'quality_flag': '|'.join(sorted(frame['quality_flag'].dropna().astype(str).unique())),
        }
        file_rows.append(file_row)

        required = ['current_a', 'voltage_v', 'timestamp_s'] if record_type == 'timeseries' else ['frequency_hz', 'impedance_real_ohm', 'impedance_imag_ohm']
        missing_fraction = {f'missing_{c}_fraction': float(frame[c].isna().mean()) if c in frame else 1.0 for c in required}
        nonmonotonic = 0
        if record_type == 'timeseries' and 'timestamp_s' in frame:
            ts = pd.to_numeric(frame['timestamp_s'], errors='coerce').dropna()
            nonmonotonic = int((ts.diff().dropna() < 0).sum())
        duplicate_keys = [c for c in ['cycle_index', 'step_index', 'timestamp_s', 'frequency_hz'] if c in frame]
        duplicate_rows = int(frame.duplicated(subset=duplicate_keys).sum()) if duplicate_keys else 0
        qc_rows.append({
            **meta,
            'record_type': record_type,
            'rows': len(frame),
            **missing_fraction,
            'nonmonotonic_timestamp_count': nonmonotonic,
            'duplicate_key_count': duplicate_rows,
            'soc_non_null': int(frame['soc'].notna().sum()) if 'soc' in frame else 0,
            'soh_non_null': int(frame['soh'].notna().sum()) if 'soh' in frame else 0,
            'qc_status': 'pass' if nonmonotonic == 0 and duplicate_rows == 0 and all(v == 0.0 for v in missing_fraction.values()) else 'review',
        })

        if record_type == 'timeseries':
            points = frame.dropna(subset=['cycle_index']).copy()
            if not points.empty:
                group_columns = ['dataset_id', 'cell_id', 'chemistry', 'test_type', 'source_file', 'cycle_index']
                summary = points.groupby(group_columns, dropna=False).agg(
                    n_points=('timestamp_s', 'size'),
                    start_time_s=('timestamp_s', 'min'),
                    end_time_s=('timestamp_s', 'max'),
                    min_voltage_v=('voltage_v', 'min'),
                    max_voltage_v=('voltage_v', 'max'),
                    min_current_a=('current_a', 'min'),
                    max_current_a=('current_a', 'max'),
                    max_charge_capacity_ah=('charge_capacity_ah', 'max'),
                    max_discharge_capacity_ah=('discharge_capacity_ah', 'max'),
                    mean_temperature_c=('temperature_c', 'mean'),
                    max_temperature_c=('temperature_max_c', 'max'),
                ).reset_index()
                summary['duration_s'] = summary['end_time_s'] - summary['start_time_s']
                summary['nominal_temperature_c'] = meta['temperature_c']
                summary['soh'] = np.nan
                summary['soh_label_status'] = 'not_available_do_not_infer_from_rate_protocol'
                cycle_parts.append(summary)
        elif record_type == 'eis':
            freq = pd.to_numeric(frame['frequency_hz'], errors='coerce')
            real = pd.to_numeric(frame['impedance_real_ohm'], errors='coerce')
            imag = pd.to_numeric(frame['impedance_imag_ohm'], errors='coerce')
            valid = pd.DataFrame({'f': freq, 'r': real, 'i': imag}).dropna()
            if not valid.empty:
                nearest_1hz = valid.iloc[(valid['f'] - 1.0).abs().argsort()[:1]]
                eis_rows.append({
                    **meta,
                    'points': len(valid),
                    'min_frequency_hz': valid['f'].min(),
                    'max_frequency_hz': valid['f'].max(),
                    'min_real_ohm': valid['r'].min(),
                    'max_real_ohm': valid['r'].max(),
                    'min_imag_ohm': valid['i'].min(),
                    'max_imag_ohm': valid['i'].max(),
                    'real_at_nearest_1hz_ohm': nearest_1hz['r'].iloc[0],
                    'imag_at_nearest_1hz_ohm': nearest_1hz['i'].iloc[0],
                    'nearest_frequency_hz': nearest_1hz['f'].iloc[0],
                })

    file_summary = pd.DataFrame(file_rows).sort_values(['record_type', 'cell_id', 'temperature_c', 'test_type', 'file_name'])
    cycle_summary = pd.concat(cycle_parts, ignore_index=True) if cycle_parts else pd.DataFrame()
    eis_summary = pd.DataFrame(eis_rows).sort_values(['cell_id', 'temperature_c', 'test_type'])
    qc_summary = pd.DataFrame(qc_rows).sort_values(['record_type', 'cell_id', 'temperature_c', 'test_type'])

    file_summary.to_csv(results_root / 'snl_lfp_file_summary.csv', index=False)
    cycle_summary.to_csv(results_root / 'snl_lfp_cycle_summary.csv', index=False)
    eis_summary.to_csv(results_root / 'snl_lfp_eis_summary.csv', index=False)
    qc_summary.to_csv(results_root / 'snl_lfp_quality_checks.csv', index=False)
    cycle_summary.to_csv(processed_root / 'cycle_summary.csv', index=False)

    run_summary = {
        'dataset': 'SNL_SANDIA_CELL_TESTING_2017',
        'chemistry': 'LFP',
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'files_attempted': int(len(index)),
        'files_processed': int(index['status'].eq('processed').sum()),
        'files_failed': int(index['status'].eq('failed').sum()),
        'timeseries_files': int(index['record_types'].eq('timeseries').sum()),
        'eis_files': int(index['record_types'].eq('eis').sum()),
        'total_unified_rows': int(index['rows'].sum()),
        'timeseries_rows': int(index.loc[index['record_types'].eq('timeseries'), 'rows'].sum()),
        'eis_rows': int(index.loc[index['record_types'].eq('eis'), 'rows'].sum()),
        'cycle_summary_rows': int(len(cycle_summary)),
        'qc_pass_files': int(qc_summary['qc_status'].eq('pass').sum()),
        'qc_review_files': int(qc_summary['qc_status'].eq('review').sum()),
        'soh_label_policy': 'SOH remains null because protocols do not provide a clean lifetime-aging label.',
    }
    (results_root / 'snl_lfp_run_summary.json').write_text(json.dumps(run_summary, indent=2, ensure_ascii=False), encoding='utf-8')

    report_lines = [
        '# SNL LFP preprocessing run report', '',
        f"- Files processed: {run_summary['files_processed']} / {run_summary['files_attempted']}",
        f"- Failed files: {run_summary['files_failed']}",
        f"- Unified rows: {run_summary['total_unified_rows']:,}",
        f"- Timeseries files/rows: {run_summary['timeseries_files']} / {run_summary['timeseries_rows']:,}",
        f"- EIS files/rows: {run_summary['eis_files']} / {run_summary['eis_rows']:,}",
        f"- Cycle-summary rows: {run_summary['cycle_summary_rows']:,}",
        f"- QC pass/review: {run_summary['qc_pass_files']} / {run_summary['qc_review_files']}", '',
        'SOH and RUL labels are not fabricated. Capacity changes in these short protocols may reflect temperature, rate, and schedule effects.',
    ]
    (results_root / 'SNL_LFP_RUN_REPORT.md').write_text('\n'.join(report_lines), encoding='utf-8')

    # Figure 1: files and rows by record type
    grouped = index.groupby('record_types').agg(files=('source_file', 'count'), rows=('rows', 'sum')).reset_index()
    plt.figure(figsize=(8, 5))
    plt.bar(grouped['record_types'], grouped['files'])
    plt.xlabel('Record type')
    plt.ylabel('Processed files')
    plt.title('SNL LFP processed files by record type')
    plt.tight_layout()
    plt.savefig(figures_root / 'processed_files_by_record_type.png', dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(grouped['record_types'], grouped['rows'])
    plt.xlabel('Record type')
    plt.ylabel('Unified rows')
    plt.title('SNL LFP unified rows by record type')
    plt.tight_layout()
    plt.savefig(figures_root / 'processed_rows_by_record_type.png', dpi=180)
    plt.close()

    # Figure 2: file-level capacity versus nominal temperature
    cap = file_summary[file_summary['record_type'].eq('timeseries') & file_summary['max_discharge_capacity_ah'].notna()].copy()
    plt.figure(figsize=(9, 6))
    for label, group in cap.groupby('test_type'):
        plt.scatter(group['temperature_c'], group['max_discharge_capacity_ah'], label=label, alpha=0.75)
    plt.xlabel('Nominal temperature / °C')
    plt.ylabel('Maximum reported discharge capacity / Ah')
    plt.title('SNL LFP capacity response across protocols and temperature')
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_root / 'capacity_vs_temperature.png', dpi=180)
    plt.close()

    # Figure 3: Regular versus modified at 35 C, cell 4
    for stem in ['LFP_4_35C_Reg_unified.csv', 'LFP_4_35C_Mod_unified.csv']:
        path = processed_root / stem
        if path.exists():
            data = pd.read_csv(path, low_memory=False)
            plt.figure(figsize=(10, 5))
            plt.plot(pd.to_numeric(data['timestamp_s'], errors='coerce') / 3600, pd.to_numeric(data['voltage_v'], errors='coerce'))
            plt.xlabel('Test time / h')
            plt.ylabel('Voltage / V')
            plt.title(stem.replace('_unified.csv', '').replace('_', ' '))
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(figures_root / stem.replace('_unified.csv', '_voltage_trace.png'), dpi=180)
            plt.close()

    # Figure 4: abuse temperature trace
    abuse_path = processed_root / 'LFP_1_25C_Abuse_unified.csv'
    if abuse_path.exists():
        data = pd.read_csv(abuse_path, low_memory=False)
        plt.figure(figsize=(10, 5))
        plt.plot(pd.to_numeric(data['timestamp_s'], errors='coerce') / 60, pd.to_numeric(data['temperature_c'], errors='coerce'))
        plt.xlabel('Test time / min')
        plt.ylabel('Mean temperature / °C')
        plt.title('LFP 1 25°C abuse test temperature')
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(figures_root / 'lfp_1_25c_abuse_temperature.png', dpi=180)
        plt.close()

        plt.figure(figsize=(10, 5))
        plt.plot(pd.to_numeric(data['timestamp_s'], errors='coerce') / 60, pd.to_numeric(data['current_a'], errors='coerce'))
        plt.xlabel('Test time / min')
        plt.ylabel('Current / A')
        plt.title('LFP 1 25°C abuse test current')
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(figures_root / 'lfp_1_25c_abuse_current.png', dpi=180)
        plt.close()

    # Figure 5: Nyquist comparison at 25 C
    plt.figure(figsize=(7, 6))
    found = False
    for stem, label in [
        ('LFP_1_Pristine_25C_unified.csv', 'Pristine'),
        ('LFP_1_Cycling_25C_unified.csv', 'Cycled'),
    ]:
        path = processed_root / stem
        if path.exists():
            data = pd.read_csv(path, low_memory=False)
            real = pd.to_numeric(data['impedance_real_ohm'], errors='coerce')
            imag = pd.to_numeric(data['impedance_imag_ohm'], errors='coerce')
            plt.plot(real, -imag, marker='o', markersize=3, label=label)
            found = True
    if found:
        plt.xlabel("Z' / Ω")
        plt.ylabel("-Z'' / Ω")
        plt.title('LFP 1 EIS comparison at 25°C')
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(figures_root / 'lfp_1_25c_eis_nyquist.png', dpi=180)
    plt.close()

    # Figure 6: QC status
    qc_counts = qc_summary['qc_status'].value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    plt.bar(qc_counts.index, qc_counts.values)
    plt.xlabel('QC status')
    plt.ylabel('Files')
    plt.title('SNL LFP preprocessing QC status')
    plt.tight_layout()
    plt.savefig(figures_root / 'qc_status_counts.png', dpi=180)
    plt.close()

    # Mirror figures into the requested week-2 pack.
    for figure in figures_root.glob('*.png'):
        (pack_root / figure.name).write_bytes(figure.read_bytes())

    print(json.dumps(run_summary, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    build_reports(args.project_root.resolve())


if __name__ == '__main__':
    main()
