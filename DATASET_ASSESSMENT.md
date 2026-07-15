# Dataset responsibility assessment

## SNL Sandia archive

### Inventory

- 374 files total
- 200 cycle workbooks
- 48 abuse workbooks
- 126 EIS text files
- 95 LFP files
  - 50 cycle workbooks
  - 12 abuse workbooks
  - 33 EIS spectra
- LFP cell identifiers: LFP_1 through LFP_6
- Nominal temperatures represented: 5, 15, 25, 35 and 45 °C

### Fit to assigned role

| Intended role | Verdict | Reason |
|---|---|---|
| LFP subset confirmation | Pass | LFP files are identifiable by filename and manifest metadata |
| Unified engineering pipeline | Pass | Point-level schema, file manifest, sample reader and preprocessing CLI are provided |
| SOC preprocessing | Pass with constraints | Time, current, voltage, cycle, step, capacity and temperature fields are present in cycle/abuse workbooks |
| Temperature/rate generalization | Pass | Multiple temperatures and regular/modified/high-current protocols are available |
| Abnormal-condition robustness | Pass | Abuse and self-heating tests are available |
| EIS degradation supplement | Pass as auxiliary evidence | Pristine and cycled spectra can be compared where paired |
| Full SOH benchmark | Fail as primary benchmark | No clean long-term lifetime capacity trajectory is present |
| RUL benchmark | Fail | End-of-life sequence and remaining-life labels are absent |

### Label policy

- Do not convert protocol capacity variation directly into aging SOH.
- Keep `soh` and RUL labels empty for this archive unless an externally justified label protocol is added.
- Use cell-level train/validation/test splits.
- Keep `cycle_regular`, `cycle_modified`, `abuse`, `eis_pristine` and `eis_cycled` as separate protocol labels.

## Stanford 49Ah

The raw files were not supplied. EV-driving, GITT, capacity, SOC and SOH fields remain unverified. The supplied reader is a candidate-column template and deliberately reports missing fields.

## Recommended project positioning

Use Stanford 49Ah as the medium-capacity EV real-driving/GITT validation dataset after its raw structure is confirmed. Use this Sandia archive as the LFP temperature/rate/abuse/EIS generalization supplement. Add a separate long-term lifetime-aging dataset if the project needs a strict degradation or RUL benchmark.
