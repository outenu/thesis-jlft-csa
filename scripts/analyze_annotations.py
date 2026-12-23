"""
アノテーション結果を集計し、第5章で使う表・図・事例リストを作成する。

使い方（~/Projects/thesis で実行）:
    python scripts/analyze_annotations.py

入力:  annotation/xlmr_common.xlsx（なければ .csv）  XLM-R の3シード共通誤り（main_category を記入済み）
       annotation/mbert_only.csv    mBERT のみの共通誤り（比較用、記入済み）
       annotation/pilot.csv         予備試行（あれば自己一致率を計算）
出力:  annotation/analysis/ 以下
       category_counts.csv          カテゴリ別の件数と割合（グループ別）
       category_by_direction.csv    XLM-R：カテゴリ × 誤りの方向
       subcategory_mentions.csv     主・副を合わせた言及数
       work_stats.csv               所要時間と迷い率（カテゴリ別）
       agreement.csv                予備試行と本アノテーションの一致（あれば）
       examples.md                  カテゴリ別の典型事例（確信度の高い順）
       fig_category_distribution.png
       summary.json                 主要な数値（Few-shot スクリプトも読む）
       tables.md                    論文・レポートに貼れる表
"""
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ANN = Path("annotation")
OUT = ANN / "analysis"
CATS = ["L1", "L2", "L3", "L4", "O"]
ALL_CODES = CATS + ["X"]
NAMES_JA = {
    "L1": "文末否定・二重否定", "L2": "オノマトペ", "L3": "皮肉・反語",
    "L4": "混合感情・条件付き評価", "O": "その他", "X": "ラベル疑義",
}
NAMES_EN = {
    "L1": "L1 Negation", "L2": "L2 Onomatopoeia", "L3": "L3 Sarcasm",
    "L4": "L4 Mixed", "O": "O Other", "X": "X Label doubt",
}


def load(path):
    """同名の .xlsx があればそちらを優先して読む（なければ CSV）"""
    xlsx = path.with_suffix(".xlsx")
    if xlsx.exists():
        from openpyxl import load_workbook
        ws = load_workbook(xlsx, read_only=True).active
        it = ws.iter_rows(values_only=True)
        header = [str(h) for h in next(it)]
        rows = [{h: ("" if v is None else str(v)) for h, v in zip(header, vals)} for vals in it if any(v is not None for v in vals)]
        for r in rows:
            if r.get("seconds", "").endswith(".0"):
                r["seconds"] = r["seconds"][:-2]
    elif path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        return []
    for r in rows:
        r["main_category"] = (r.get("main_category") or "").strip().upper()
        r["sub_list"] = [s.strip().upper() for s in (r.get("sub_category") or "").replace("、", ",").split(",") if s.strip()]
    return rows


def check(rows, name):
    done = [r for r in rows if r["main_category"]]
    bad = [r for r in done if r["main_category"] not in ALL_CODES]
    bad += [r for r in done if any(s not in ALL_CODES for s in r["sub_list"])]
    print(f"{name}: {len(done)}/{len(rows)} 件記入済み")
    for r in bad:
        print(f"  [要確認] {r['id']}: main='{r['main_category']}' sub='{r.get('sub_category', '')}'")
    return [r for r in done if r["main_category"] in ALL_CODES]


def counts(rows):
    c = Counter(r["main_category"] for r in rows)
    n_x = c.get("X", 0)
    n_valid = sum(c[k] for k in CATS)
    out = {"total": len(rows), "label_doubt_X": n_x, "analyzed": n_valid}
    for k in CATS:
        out[k] = c.get(k, 0)
        out[k + "_pct"] = round(100 * c.get(k, 0) / n_valid, 1) if n_valid else 0.0
    return out


def kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def plot(groups, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ImportError:
        print("matplotlib がないため図は作成しない")
        return
    jp = None
    for name in ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Yu Gothic", "Noto Sans CJK JP", "IPAexGothic"]:
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            jp = name
            break
    if jp:
        plt.rcParams["font.family"] = jp
        labels = [f"{k}\n{NAMES_JA[k]}" for k in CATS]
        ylabel = "誤分類に占める割合（%）"
    else:
        labels = [NAMES_EN[k] for k in CATS]
        ylabel = "Share of misclassifications (%)"

    colors = ["#257de0", "#f47230", "#00b894"]
    hatches = ["", "//", ".."]
    n = len(groups)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    for i, (gname, c) in enumerate(groups):
        xs = [j + (i - (n - 1) / 2) * width for j in range(len(CATS))]
        vals = [c[k + "_pct"] for k in CATS]
        bars = ax.bar(xs, vals, width * 0.92, color=colors[i], hatch=hatches[i],
                      edgecolor="white", linewidth=0.8, label=f"{gname}（n={c['analyzed']}）" if jp else f"{gname} (n={c['analyzed']})")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color="#333333")
    ax.set_xticks(range(len(CATS)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    print(f"図: {path}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    xlmr = check(load(ANN / "xlmr_common.csv"), "xlmr_common.csv")
    mbert = check(load(ANN / "mbert_only.csv"), "mbert_only.csv")
    pilot = check(load(ANN / "pilot.csv"), "pilot.csv")
    if not xlmr:
        print("xlmr_common.csv に記入済みの行がないため終了")
        return

    both = [r for r in xlmr if r.get("also_mbert") == "Y"]
    xonly = [r for r in xlmr if r.get("also_mbert") != "Y"]
    groups = [("XLM-R 共通誤り", counts(xlmr)), ("うち mBERT も誤り", counts(both)), ("うち XLM-R のみ", counts(xonly))]
    if mbert:
        groups.append(("mBERT のみ", counts(mbert)))

    header = ["group", "total", "label_doubt_X", "analyzed"] + [x for k in CATS for x in (k, k + "_pct")]
    write_csv(OUT / "category_counts.csv", header, [[g] + [c[h] for h in header[1:]] for g, c in groups])

    dir_rows = []
    for k in ALL_CODES:
        sub = [r for r in xlmr if r["main_category"] == k]
        p2n = sum(1 for r in sub if r["true_label"] == "positive")
        n2p = sum(1 for r in sub if r["true_label"] == "negative")
        dir_rows.append([k, NAMES_JA[k], p2n, n2p, len(sub)])
    write_csv(OUT / "category_by_direction.csv", ["category", "name", "positive_to_negative", "negative_to_positive", "total"], dir_rows)

    def mentions(rows):
        c = Counter()
        for r in rows:
            for k in {r["main_category"], *r["sub_list"]}:
                c[k] += 1
        return c
    mx, mm = mentions(xlmr), mentions(mbert)
    write_csv(OUT / "subcategory_mentions.csv", ["category", "name", "xlmr_mentions", "mbert_only_mentions"],
              [[k, NAMES_JA[k], mx.get(k, 0), mm.get(k, 0)] for k in ALL_CODES])

    work = []
    allrows = xlmr + mbert
    for k in ALL_CODES:
        sub = [r for r in allrows if r["main_category"] == k]
        secs = [float(r["seconds"]) for r in sub if (r.get("seconds") or "").strip().replace(".", "", 1).isdigit()]
        hes = sum(1 for r in sub if (r.get("hesitation") or "").strip().upper() == "Y")
        work.append([k, len(sub), round(statistics.mean(secs), 1) if secs else "", round(statistics.median(secs), 1) if secs else "",
                     round(100 * hes / len(sub), 1) if sub else ""])
    secs_all = [float(r["seconds"]) for r in allrows if (r.get("seconds") or "").strip().replace(".", "", 1).isdigit()]
    write_csv(OUT / "work_stats.csv", ["category", "n", "mean_seconds", "median_seconds", "hesitation_pct"], work)

    agreement = None
    if pilot:
        main_by_sent = {r["sentence"]: r["main_category"] for r in xlmr}
        pairs = [(r["main_category"], main_by_sent[r["sentence"]]) for r in pilot if r["sentence"] in main_by_sent]
        if pairs:
            a, b = zip(*pairs)
            agree = sum(x == y for x, y in pairs)
            agreement = {"n": len(pairs), "agree": agree, "rate_pct": round(100 * agree / len(pairs), 1), "kappa": kappa(list(a), list(b))}
            write_csv(OUT / "agreement.csv", ["pilot_id", "pilot", "main"],
                      [[r["id"], r["main_category"], main_by_sent[r["sentence"]]] for r in pilot if r["sentence"] in main_by_sent])

    with (OUT / "examples.md").open("w", encoding="utf-8") as f:
        f.write("# カテゴリ別の典型事例（XLM-R 共通誤り、確信度の高い順）\n\n")
        for k in ALL_CODES:
            sub = sorted([r for r in xlmr if r["main_category"] == k], key=lambda r: -float(r["mean_confidence"]))
            f.write(f"## {k} {NAMES_JA[k]}（{len(sub)}件）\n\n")
            for r in sub[:5]:
                f.write(f"- {r['id']}　正解 {r['true_label']} → 予測 {r['pred_label']}（確信度 {float(r['mean_confidence']):.3f}"
                        f"{'、mBERT も誤り' if r.get('also_mbert') == 'Y' else ''}）\n")
                f.write(f"    - 本文：{r['sentence']}\n")
                if r.get("evidence"):
                    f.write(f"    - 根拠語句：{r['evidence']}\n")
                if r.get("memo"):
                    f.write(f"    - メモ：{r['memo']}\n")
            f.write("\n")

    plot_groups = [groups[0]] + ([groups[-1]] if mbert else [])
    plot(plot_groups, OUT / "fig_category_distribution.png")

    with (OUT / "tables.md").open("w", encoding="utf-8") as f:
        f.write("| カテゴリ | " + " | ".join(f"{g}（n={c['analyzed']}）" for g, c in groups) + " |\n")
        f.write("|---|" + "---|" * len(groups) + "\n")
        for k in CATS:
            f.write(f"| {k} {NAMES_JA[k]} | " + " | ".join(f"{c[k]}（{c[k + '_pct']}%）" for _, c in groups) + " |\n")
        f.write("\nラベル疑義（X）は集計から除外：" + "、".join(f"{g} {c['label_doubt_X']}件" for g, c in groups) + "\n")

    summary = {
        "groups": {g: c for g, c in groups},
        "xlmr_weights": {k: groups[0][1][k + "_pct"] / 100 for k in ["L1", "L2", "L3", "L4"]},
        "seconds_mean": round(statistics.mean(secs_all), 1) if secs_all else None,
        "agreement": agreement,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    for g, c in groups:
        print(f"{g}: 分析対象 {c['analyzed']} 件（X {c['label_doubt_X']} 件除外） "
              + " ".join(f"{k}={c[k]}({c[k + '_pct']}%)" for k in CATS))
    if secs_all:
        print(f"1件あたり平均 {statistics.mean(secs_all):.0f} 秒")
    if agreement:
        print(f"予備試行との一致率 {agreement['rate_pct']}%（{agreement['agree']}/{agreement['n']}、κ={agreement['kappa']}）")
    print(f"出力先: {OUT}/")


if __name__ == "__main__":
    main()
