"""Evaluate all 4 SAVED checkpoints on the held-out test set and write the Lab 3 artefacts.

Run:  python -m src.benchmark

Outputs (experiments/):
  lab3_baselines_table.csv, learning_curves.png, confusion_matrices.png, pr_curves.png,
  gap_analysis_facts.md  (numbers to build your Gap Analysis paragraph on)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve

from src.baselines.models import build_model
from src.data_pipeline import load_splits
from src.metrics import (best_f1_threshold, bootstrap_pr_auc, compute_metrics,
                         count_params_m, latency_ms_per_sample, predict_proba)
from src.utils import ensure_dir, load_config, load_json


def load_checkpoint(entry, cfg):
    model = build_model(entry["model_name"], entry["input_dim"])
    state = torch.load(os.path.join(cfg["paths"]["baselines_dir"], entry["filename"]), map_location="cpu")
    model.load_state_dict(state)
    return model.eval()


def plot_learning_curves(entries, cfg):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, e in zip(axes.ravel(), entries):
        h = load_json(os.path.join(cfg["paths"]["experiments_dir"], f"history_{e['model_name']}.json"))
        ep = np.arange(1, len(h["train_loss"]) + 1)
        ax.plot(ep, h["train_loss"], label="train loss"); ax.plot(ep, h["val_loss"], label="val loss")
        ax.axvline(e["best_val_epoch"], color="gray", ls="--", lw=1, label="best epoch")
        ax2 = ax.twinx(); ax2.plot(ep, h["val_pr_auc"], color="green", label="val PR-AUC"); ax2.set_ylim(0, 1)
        ax.set_title(e["model_name"]); ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax2.set_ylabel("PR-AUC")
        ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(cfg["paths"]["experiments_dir"], "learning_curves.png"), dpi=150)
    plt.close(fig)


def plot_confusions(results, cfg):
    fig, axes = plt.subplots(1, len(results), figsize=(3.6 * len(results), 3.6))
    for ax, (name, m) in zip(np.atleast_1d(axes), results.items()):
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["legit", "fraud"]); ax.set_yticks([0, 1], ["legit", "fraud"])
        ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(name)
    fig.tight_layout(); fig.savefig(os.path.join(cfg["paths"]["experiments_dir"], "confusion_matrices.png"), dpi=150)
    plt.close(fig)


def plot_pr_curves(curves, cfg):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, (y, p) in curves.items():
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, label=name)
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title("Precision-Recall curves (test set)")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(cfg["paths"]["experiments_dir"], "pr_curves.png"), dpi=150); plt.close(fig)


def gap_facts(df: pd.DataFrame) -> str:
    lines = ["# Facts for the Gap Analysis (auto-generated - interpret them in your own words)\n"]
    lines.append(f"- Highest PR-AUC: **{df.loc[df.pr_auc.idxmax(), 'model']}** ({df.pr_auc.max():.4f}); "
                 f"lowest: **{df.loc[df.pr_auc.idxmin(), 'model']}** ({df.pr_auc.min():.4f}).")
    lines.append(f"- Lowest fraud recall: **{df.loc[df.recall_fraud.idxmin(), 'model']}** "
                 f"({df.recall_fraud.min():.3f}); lowest fraud precision: "
                 f"**{df.loc[df.precision_fraud.idxmin(), 'model']}** ({df.precision_fraud.min():.3f}).")
    lines.append(f"- Most missed frauds (FN): **{df.loc[df.FN.idxmax(), 'model']}** ({int(df.FN.max())}); "
                 f"most false alarms (FP): **{df.loc[df.FP.idxmax(), 'model']}** ({int(df.FP.max())}).")
    lines.append(f"- Slowest: **{df.loc[df.latency_ms.idxmax(), 'model']}** ({df.latency_ms.max():.3f} ms/sample); "
                 f"largest: **{df.loc[df.params_M.idxmax(), 'model']}** ({df.params_M.max():.3f} M params).")
    lines.append(f"- Accuracy ranges only {df.accuracy.min():.4f}-{df.accuracy.max():.4f}, which hides the "
                 f"differences visible in PR-AUC ({df.pr_auc.min():.3f}-{df.pr_auc.max():.3f}).")
    lines.append("- Report the PR-AUC 95% bootstrap CIs: if they overlap, the models are statistically hard to separate "
                 "(the test set contains very few frauds).")
    return "\n".join(lines) + "\n"


def main():
    cfg = load_config()
    ec = cfg["eval"]
    manifest = load_json(cfg["paths"]["manifest"])
    data = load_splits(cfg)
    rows, results, curves = [], {}, {}
    for e in manifest["models"]:
        model = load_checkpoint(e, cfg)
        p_val = predict_proba(model, data["X_val"])
        p_test = predict_proba(model, data["X_test"])
        thr = best_f1_threshold(data["y_val"], p_val)                       # threshold from VAL only
        m = compute_metrics(data["y_test"], p_test, thr, ec["precision_target"])
        lo, hi = bootstrap_pr_auc(data["y_test"], p_test, ec["bootstrap_rounds"], cfg["seed"])
        row = {"model": e["model_name"], **m, "pr_auc_ci95": f"[{lo:.3f}, {hi:.3f}]",
               "params_M": round(count_params_m(model), 4),
               "latency_ms": round(latency_ms_per_sample(model, e["input_dim"], "cpu",
                                                         ec["latency_warmup"], ec["latency_samples"]), 4),
               "size_mb": e["size_mb"], "best_val_epoch": e["best_val_epoch"]}
        rows.append(row); results[e["model_name"]] = m; curves[e["model_name"]] = (data["y_test"], p_test)
        print(f"[bench] {e['model_name']}: PR-AUC={m['pr_auc']:.4f} F1(fraud)={m['f1_fraud']:.4f} "
              f"recall={m['recall_fraud']:.3f} precision={m['precision_fraud']:.3f}")

    df = pd.DataFrame(rows)
    out = ensure_dir(cfg["paths"]["experiments_dir"])
    df.to_csv(os.path.join(out, "lab3_baselines_table.csv"), index=False)
    plot_learning_curves(manifest["models"], cfg)
    plot_confusions(results, cfg)
    plot_pr_curves(curves, cfg)
    with open(os.path.join(out, "gap_analysis_facts.md"), "w") as f:
        f.write(gap_facts(df))
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(df[["model", "accuracy", "precision_fraud", "recall_fraud", "f1_fraud", "f1_macro",
                  "roc_auc", "pr_auc", "mcc", "params_M", "latency_ms"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
