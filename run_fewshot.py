"""
第3段階：Few-shot 適応実験。

IMDB で学習した XLM-R（ゼロショット転移モデル）に、少量の日本語データ（MARC-ja train）を
追加学習させ、サンプルの選び方による性能差を比較する。

選び方（strategy）:
    random  : 無作為に選ぶ（ベースライン）
    hard    : ゼロショットモデルが誤る、または確信度の低い難しいサンプルから選ぶ
    guided  : hard の中から、誤り分析のカテゴリ比率に合わせて L1〜L4 の特徴を持つサンプルを優先して選ぶ
              （比率は annotation/analysis/summary.json から読む。なければ均等）

使い方（~/Projects/thesis で実行）:
    python run_fewshot.py --dry     # 少量データで動作確認（Mac で数分）
    python run_fewshot.py           # 本実験（GPU で約30〜40分）

出力: results/fewshot/
    {strategy}_k{k}_seed{seed}.json   各実験の結果
    summary.csv                       戦略 × k ごとの平均 ± 標準偏差
    fig_learning_curve.png            学習曲線
    selected/                         選ばれたサンプル（再現用、公開リポジトリには上げない）
"""
import argparse
import csv
import gc
import json
import math
import os
import random
import re
import shutil
import statistics
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from datasets import Dataset, load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments, set_seed)

from src.data import load_imdb, load_marc_ja_val

MODEL = "xlm-roberta-base"
MAX_LEN = 256
OUT = Path("results/fewshot")
CKPT = Path("/tmp/fewshot_base")

# ゼロショットモデルの学習設定（Step 2 と同じ）
BASE = dict(n_train=25000, epochs=3, batch=32, lr=2e-5)
# Few-shot の追加学習設定
FS = dict(batch=16, lr=1e-5, min_epochs=5, min_steps=50)
HARD_CONF = 0.7

# 誤り分析カテゴリの表層的な手がかり（L3 は近似）
FEATURES = {
    "L1": re.compile(r"(ない|なかった|ません|ませんでした|なし|ず)[。、！!？?」）)\s]|(ない|なかった|ません)$"),
    "L2": re.compile(r"([ぁ-ゖァ-ヺ]{2})\1"),
    "L3": re.compile(r"(さすが|流石|見事に|ありがた|大した|結構な|素晴らしい)"),
    "L4": re.compile(r"(けど|けれど|しかし|ただ、|ただし|一方|だが|のに|ものの|以外は|を除けば|が、)"),
}


def flip(ex):
    ex["label"] = 1 - ex["label"]
    return ex


def load_marc_pool(n, seed=0):
    """MARC-ja train（0=pos,1=neg → 反転して 0=neg,1=pos）から n 件を無作為に取る"""
    ds = load_dataset("shunk031/JGLUE", "MARC-ja", trust_remote_code=True)["train"]
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    return ds.map(flip)


def tokenize(tokenizer, ds):
    return ds.map(lambda b: tokenizer(b["sentence"], truncation=True, padding="max_length", max_length=MAX_LEN),
                  batched=True)


def train(model, tokenizer, ds, seed, epochs, batch, lr, tag):
    args = TrainingArguments(
        output_dir=f"/tmp/{tag}", num_train_epochs=epochs, per_device_train_batch_size=batch,
        learning_rate=lr, warmup_ratio=0.1, weight_decay=0.01, logging_steps=50,
        save_strategy="no", report_to="none", seed=seed, fp16=torch.cuda.is_available(),
    )
    Trainer(model=model, args=args, train_dataset=tokenize(tokenizer, ds)).train()
    return model


@torch.no_grad()
def predict(model, tokenizer, sentences, bs=256):
    model.eval()
    preds, confs = [], []
    for i in range(0, len(sentences), bs):
        enc = tokenizer(sentences[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.autocast("cuda", enabled=torch.cuda.is_available()):
            logits = model(**enc).logits
        p = torch.softmax(logits.float(), dim=-1)
        preds += p.argmax(-1).cpu().tolist()
        confs += p.max(-1).values.cpu().tolist()
    return preds, confs


def load_common_errors():
    """誤り分析の対象（XLM-R の3シード共通誤り）。カテゴリが記入済みなら一緒に読む"""
    path = Path("annotation/xlmr_common.csv")
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [{"sentence": r["sentence"], "label": 1 if r["true_label"] == "positive" else 0,
             "category": (r.get("main_category") or "").strip().upper() or "-"} for r in rows]


def load_weights():
    path = Path("annotation/analysis/summary.json")
    if path.exists():
        w = json.loads(path.read_text(encoding="utf-8")).get("xlmr_weights") or {}
        s = sum(w.values())
        if s > 0:
            return {k: v / s for k, v in w.items()}, "annotation"
    return {k: 0.25 for k in FEATURES}, "uniform"


def evaluate(model, tokenizer, marc_val, common):
    yp, _ = predict(model, tokenizer, marc_val["sentence"])
    yt = marc_val["label"]
    out = {"macro_f1": f1_score(yt, yp, average="macro"), "accuracy": accuracy_score(yt, yp)}
    if common:
        cp, _ = predict(model, tokenizer, [r["sentence"] for r in common])
        fixed = {}
        for r, p in zip(common, cp):
            c = r["category"]
            fixed.setdefault(c, [0, 0])
            fixed[c][1] += 1
            fixed[c][0] += int(p == r["label"])
        out["common_errors_fixed"] = {c: {"fixed": a, "total": b} for c, (a, b) in sorted(fixed.items())}
        out["common_errors_fixed_total"] = sum(a for a, _ in fixed.values())
    return out


def select(pool, pool_pred, pool_conf, strategy, k, seed, weights):
    rng = random.Random(seed * 1000 + k)
    idx_by_label = {0: [], 1: []}
    hard_by_label = {0: [], 1: []}
    for i, (y, p, c) in enumerate(zip(pool["label"], pool_pred, pool_conf)):
        idx_by_label[y].append(i)
        if p != y or c < HARD_CONF:
            hard_by_label[y].append(i)

    chosen = []
    for y in (0, 1):
        need = k // 2 if y == 0 else k - k // 2
        if strategy == "random":
            chosen += rng.sample(idx_by_label[y], need)
            continue
        hard = hard_by_label[y][:]
        rng.shuffle(hard)
        if strategy == "hard":
            picked = hard[:need]
        else:
            picked, used = [], set()
            for cat, w in weights.items():
                quota = round(need * w)
                cands = [i for i in hard if i not in used and FEATURES[cat].search(pool[i]["sentence"])]
                for i in cands[:quota]:
                    picked.append(i)
                    used.add(i)
            picked += [i for i in hard if i not in used][:need - len(picked)]
            picked = picked[:need]
        if len(picked) < need:
            rest = [i for i in idx_by_label[y] if i not in set(picked)]
            picked += rng.sample(rest, need - len(picked))
        chosen += picked
    rng.shuffle(chosen)
    return chosen


def plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ks = sorted({r["k"] for r in rows})
    pos = {k: i for i, k in enumerate(ks)}
    style = {"random": ("#257de0", "o", "-"), "hard": ("#f47230", "s", "--"), "guided": ("#00b894", "^", "-.")}
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    base = [r for r in rows if r["k"] == 0]
    for s, (col, mk, ls) in style.items():
        pts = base + sorted([r for r in rows if r["strategy"] == s], key=lambda r: r["k"])
        if len(pts) <= len(base):
            continue
        xs = [pos[r["k"]] for r in pts]
        ys = [r["macro_f1_mean"] for r in pts]
        es = [r["macro_f1_std"] for r in pts]
        ax.errorbar(xs, ys, yerr=es, color=col, marker=mk, markersize=6, linestyle=ls, linewidth=2,
                    capsize=3, label=s)
        ax.annotate(s, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color="#333333")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Number of Japanese training samples (k)")
    ax.set_ylabel("MARC-ja Macro-F1")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    print(f"図: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="少量データで動作確認する")
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--ks", default="50,100,200,500")
    ap.add_argument("--strategies", default="random,hard,guided")
    ap.add_argument("--pool", type=int, default=30000)
    a = ap.parse_args()

    seeds = [int(s) for s in a.seeds.split(",")]
    ks = [int(k) for k in a.ks.split(",")]
    strategies = a.strategies.split(",")
    base_cfg = dict(BASE)
    n_pool = a.pool
    if a.dry:
        seeds, ks, n_pool = seeds[:1], [10, 20], 400
        base_cfg.update(n_train=300, epochs=1)

    out = OUT / ("dry" if a.dry else "")
    (out / "selected").mkdir(parents=True, exist_ok=True)
    weights, wsrc = load_weights()
    print(f"CUDA: {torch.cuda.is_available()}  weights({wsrc}): {weights}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    imdb_train, _ = load_imdb(base_cfg["n_train"])
    marc_val = load_marc_ja_val()
    if a.dry:
        marc_val = marc_val.shuffle(seed=0).select(range(300))
    pool = load_marc_pool(n_pool)
    common = load_common_errors()
    print(f"IMDB {len(imdb_train)} / MARC-ja val {len(marc_val)} / pool {len(pool)} / common errors {len(common)}")

    results = []
    for seed in seeds:
        t0 = time.time()
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
        train(model, tokenizer, imdb_train, seed, base_cfg["epochs"], base_cfg["batch"], base_cfg["lr"], f"base_{seed}")
        ckpt = CKPT / str(seed)
        model.save_pretrained(ckpt)
        r0 = {"strategy": "zero-shot", "k": 0, "seed": seed, **evaluate(model, tokenizer, marc_val, common)}
        results.append(r0)
        (out / f"zeroshot_seed{seed}.json").write_text(json.dumps(r0, ensure_ascii=False, indent=2))
        print(f"[seed {seed}] zero-shot Macro-F1 {r0['macro_f1']:.4f}  ({time.time() - t0:.0f}s)")

        pool_pred, pool_conf = predict(model, tokenizer, pool["sentence"])
        n_hard = sum(1 for y, p, c in zip(pool["label"], pool_pred, pool_conf) if p != y or c < HARD_CONF)
        print(f"[seed {seed}] pool の難しいサンプル: {n_hard}/{len(pool)}")
        del model
        gc.collect()
        torch.cuda.empty_cache()

        for strategy in strategies:
            for k in ks:
                t1 = time.time()
                idx = select(pool, pool_pred, pool_conf, strategy, k, seed, weights)
                sub = pool.select(idx)
                (out / "selected" / f"{strategy}_k{k}_seed{seed}.json").write_text(
                    json.dumps([{"sentence": s, "label": y} for s, y in zip(sub["sentence"], sub["label"])], ensure_ascii=False, indent=1))
                set_seed(seed)
                model = AutoModelForSequenceClassification.from_pretrained(ckpt)
                steps_per_epoch = math.ceil(k / FS["batch"])
                epochs = max(FS["min_epochs"], math.ceil(FS["min_steps"] / steps_per_epoch))
                train(model, tokenizer, sub, seed, epochs, FS["batch"], FS["lr"], f"fs_{strategy}_{k}_{seed}")
                r = {"strategy": strategy, "k": k, "seed": seed, "epochs": epochs, **evaluate(model, tokenizer, marc_val, common)}
                results.append(r)
                (out / f"{strategy}_k{k}_seed{seed}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2))
                print(f"[seed {seed}] {strategy:7s} k={k:4d}  Macro-F1 {r['macro_f1']:.4f}"
                      + (f"  共通誤り修正 {r['common_errors_fixed_total']}/{len(common)}" if common else "")
                      + f"  ({time.time() - t1:.0f}s)")
                del model
                gc.collect()
                torch.cuda.empty_cache()
        shutil.rmtree(ckpt, ignore_errors=True)

    rows = []
    groups = {}
    for r in results:
        groups.setdefault((r["strategy"], r["k"]), []).append(r)
    for (s, k), rs in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
        f1s = [r["macro_f1"] for r in rs]
        accs = [r["accuracy"] for r in rs]
        fixed = [r.get("common_errors_fixed_total", 0) for r in rs]
        rows.append({
            "strategy": s, "k": k, "n_seeds": len(rs),
            "macro_f1_mean": round(statistics.mean(f1s), 4),
            "macro_f1_std": round(statistics.stdev(f1s), 4) if len(f1s) > 1 else 0.0,
            "accuracy_mean": round(statistics.mean(accs), 4),
            "common_errors_fixed_mean": round(statistics.mean(fixed), 1),
        })
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    plot(rows, out / "fig_learning_curve.png")

    print()
    print(f"{'strategy':10s}{'k':>6s}{'Macro-F1':>20s}{'共通誤り修正':>14s}")
    for r in rows:
        print(f"{r['strategy']:10s}{r['k']:6d}{r['macro_f1_mean']:>12.4f} ± {r['macro_f1_std']:.4f}{r['common_errors_fixed_mean']:>12.1f}")
    print(f"出力先: {out}/")


if __name__ == "__main__":
    main()
