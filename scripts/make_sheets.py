"""
アノテーション用の CSV を、Excel で作業しやすい .xlsx に変換する。

- 本文が全文読めるよう折り返し表示にする
- 「=」や「-」で始まる本文が数式（#NAME?）にならないよう、すべて文字列として書き込む
- main_category と hesitation はプルダウンから選ぶ形にする（入力ミス防止）

使い方（~/Projects/thesis で実行）:
    pip install openpyxl
    python scripts/make_sheets.py

既に .xlsx がある場合は、記入済みの内容を守るため上書きしない（--force で上書き）。
"""
import argparse
import csv
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ANN = Path("annotation")
FILES = ["pilot", "xlmr_common", "mbert_only"]
WIDTH = {"id": 7, "sentence": 70, "true_label": 10, "pred_label": 10, "mean_confidence": 9, "also_mbert": 7,
         "main_category": 9, "sub_category": 10, "evidence": 22, "hesitation": 8, "seconds": 8, "memo": 30}
INPUT = {"main_category", "sub_category", "evidence", "hesitation", "seconds", "memo"}


def convert(name, force):
    src, dst = ANN / f"{name}.csv", ANN / f"{name}.xlsx"
    if not src.exists():
        print(f"{src} がないためスキップ")
        return
    if dst.exists() and not force:
        print(f"{dst} は既にあるため上書きしない（--force で上書き）")
        return
    with src.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    header = list(rows[0].keys())

    wb = Workbook()
    ws = wb.active
    ws.title = name
    ws.append(header)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        if cell.value in INPUT:
            cell.fill = PatternFill("solid", fgColor="FFF2CC")
    for r in rows:
        ws.append([r[h] for h in header])
        for cell in ws[ws.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"
            h = header[cell.column - 1]
            if h == "mean_confidence":
                cell.value = float(cell.value)
                cell.number_format = "0.000"
            cell.alignment = Alignment(wrap_text=(h in {"sentence", "evidence", "memo"}), vertical="top")

    for i, h in enumerate(header, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = WIDTH.get(h, 10)
    ws.freeze_panes = "C2"

    last = ws.max_row
    col = {h: ws.cell(1, i).column_letter for i, h in enumerate(header, 1)}
    dv_cat = DataValidation(type="list", formula1='"L1,L2,L3,L4,X,O"', allow_blank=True,
                            error="L1 / L2 / L3 / L4 / X / O から選んでください", showErrorMessage=True)
    dv_cat.add(f"{col['main_category']}2:{col['main_category']}{last}")
    dv_yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    dv_yn.add(f"{col['hesitation']}2:{col['hesitation']}{last}")
    dv_sec = DataValidation(type="whole", operator="between", formula1="0", formula2="3600", allow_blank=True,
                            error="秒数（整数）を入れてください", showErrorMessage=True)
    dv_sec.add(f"{col['seconds']}2:{col['seconds']}{last}")
    for dv in (dv_cat, dv_yn, dv_sec):
        ws.add_data_validation(dv)

    wb.save(dst)
    print(f"{dst}: {len(rows)} 行")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for name in FILES:
        convert(name, a.force)


if __name__ == "__main__":
    main()
