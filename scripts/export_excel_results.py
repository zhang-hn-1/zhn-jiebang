#!/usr/bin/env python3
"""Export SNL preprocessing summaries and representative data samples to Excel."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

TITLE_FILL = PatternFill('solid', fgColor='1F4E78')
HEADER_FILL = PatternFill('solid', fgColor='D9EAF7')
SECTION_FILL = PatternFill('solid', fgColor='E2F0D9')
WHITE_FONT = Font(color='FFFFFF', bold=True, size=14)
HEADER_FONT = Font(bold=True)
THIN = Side(style='thin', color='B7B7B7')
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def safe_value(value):
    if pd.isna(value):
        return None
    if hasattr(value, 'item'):
        try:
            return value.item()
        except Exception:
            pass
    return value


def write_dataframe(ws, df: pd.DataFrame, start_row: int = 3) -> None:
    for column_index, column in enumerate(df.columns, 1):
        cell = ws.cell(start_row, column_index, column)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = BORDER

    for row_index, row in enumerate(df.itertuples(index=False, name=None), start_row + 1):
        for column_index, value in enumerate(row, 1):
            cell = ws.cell(row_index, column_index, safe_value(value))
            cell.border = BORDER

    for column_index, column in enumerate(df.columns, 1):
        width = min(max(len(str(column)) + 3, 12), 28)
        ws.column_dimensions[get_column_letter(column_index)].width = width
    ws.freeze_panes = f'A{start_row + 1}'
    ws.auto_filter.ref = f'A{start_row}:{get_column_letter(len(df.columns))}{start_row + len(df)}'


def add_title(ws, title: str, last_column: int) -> None:
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max(last_column, 1))
    cell = ws.cell(1, 1, title)
    cell.fill = TITLE_FILL
    cell.font = WHITE_FONT
    cell.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[1].height = 24


def build(project_root: Path) -> tuple[Path, Path]:
    processed = project_root / 'data' / 'processed' / 'snl'
    results = project_root / 'results'

    run_summary = json.loads((results / 'snl_lfp_run_summary.json').read_text(encoding='utf-8'))
    file_summary = pd.read_csv(results / 'snl_lfp_file_summary.csv')
    cycle_summary = pd.read_csv(results / 'snl_lfp_cycle_summary.csv')
    eis_summary = pd.read_csv(results / 'snl_lfp_eis_summary.csv')
    quality = pd.read_csv(results / 'snl_lfp_quality_checks.csv')
    processed_index = pd.read_csv(processed / 'processed_index.csv')

    report_path = results / 'snl_lfp_run_report.xlsx'
    wb = Workbook()
    ws = wb.active
    ws.title = 'Run_Summary'
    add_title(ws, 'SNL LFP preprocessing run report / 运行结果', 6)
    summary_rows = [
        ('Files attempted', run_summary['files_attempted'], '尝试处理文件数'),
        ('Files processed', run_summary['files_processed'], '成功文件数'),
        ('Files failed', run_summary['files_failed'], '失败文件数'),
        ('Unified rows', run_summary['total_unified_rows'], '统一格式总行数'),
        ('Timeseries files', run_summary['timeseries_files'], '时序文件数'),
        ('Timeseries rows', run_summary['timeseries_rows'], '时序数据行数'),
        ('EIS files', run_summary['eis_files'], '阻抗文件数'),
        ('EIS rows', run_summary['eis_rows'], '阻抗数据行数'),
        ('Cycle summary rows', run_summary['cycle_summary_rows'], '循环级汇总行数'),
        ('QC pass files', run_summary['qc_pass_files'], '质量检查通过文件'),
        ('QC review files', run_summary['qc_review_files'], '需要复核文件'),
    ]
    summary_df = pd.DataFrame(summary_rows, columns=['Metric', 'Value', '说明'])
    write_dataframe(ws, summary_df)
    ws['E3'] = 'Record type'; ws['F3'] = 'Files'; ws['G3'] = 'Rows'
    for cell in ws[3][4:7]:
        cell.fill = HEADER_FILL; cell.font = HEADER_FONT; cell.border = BORDER
    ws.append([])
    ws['E4'] = 'timeseries'; ws['F4'] = run_summary['timeseries_files']; ws['G4'] = run_summary['timeseries_rows']
    ws['E5'] = 'eis'; ws['F5'] = run_summary['eis_files']; ws['G5'] = run_summary['eis_rows']
    chart = BarChart()
    chart.title = 'Processed files'
    chart.y_axis.title = 'Files'
    data = Reference(ws, min_col=6, min_row=3, max_row=5)
    cats = Reference(ws, min_col=5, min_row=4, max_row=5)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    chart.height = 7
    chart.width = 11
    ws.add_chart(chart, 'E7')
    ws['A17'] = 'Label policy / 标签策略'
    ws['A17'].fill = SECTION_FILL
    ws['A17'].font = HEADER_FONT
    ws.merge_cells('A17:F17')
    ws['A18'] = run_summary['soh_label_policy']
    ws.merge_cells('A18:F19')
    ws['A18'].alignment = Alignment(wrap_text=True, vertical='top')

    for sheet_name, df in [
        ('File_Summary', file_summary),
        ('Cycle_Summary', cycle_summary),
        ('EIS_Summary', eis_summary),
        ('Quality_Checks', quality),
        ('Processed_Index', processed_index),
    ]:
        sheet = wb.create_sheet(sheet_name)
        add_title(sheet, sheet_name.replace('_', ' '), len(df.columns))
        write_dataframe(sheet, df)
    wb.save(report_path)

    sample_path = processed / 'snl_lfp_processed_samples.xlsx'
    sample_wb = Workbook()
    sample_ws = sample_wb.active
    sample_ws.title = 'Run_Summary'
    add_title(sample_ws, 'SNL LFP processed data sample workbook', 4)
    write_dataframe(sample_ws, summary_df)

    samples = [
        ('Sample_Reg', 'LFP_4_25C_Reg_unified.csv'),
        ('Sample_Mod', 'LFP_4_35C_Mod_unified.csv'),
        ('Sample_Abuse', 'LFP_1_25C_Abuse_unified.csv'),
        ('Sample_EIS', 'LFP_1_Pristine_25C_unified.csv'),
    ]
    for sheet_name, file_name in samples:
        frame = pd.read_csv(processed / file_name, low_memory=False).head(1500)
        sheet = sample_wb.create_sheet(sheet_name)
        add_title(sheet, sheet_name.replace('_', ' '), len(frame.columns))
        write_dataframe(sheet, frame)

    for sheet_name, df in [
        ('File_Summary', file_summary),
        ('Cycle_Summary', cycle_summary),
        ('EIS_Summary', eis_summary),
        ('Quality_Checks', quality),
        ('Processed_Index', processed_index),
    ]:
        sheet = sample_wb.create_sheet(sheet_name)
        add_title(sheet, sheet_name.replace('_', ' '), len(df.columns))
        write_dataframe(sheet, df)
    sample_wb.save(sample_path)
    return report_path, sample_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    report, samples = build(args.project_root.resolve())
    print(report)
    print(samples)


if __name__ == '__main__':
    main()
