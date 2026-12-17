"""Aggregate the topology x seed runs: mean +/- std over seeds, paired differences, plots.

    python aggregate_topologies.py --runs runs --logs "topo_6w.o132013.*"

Reads runs/topo6w_<topology>_s<seed>/<w..>/summary.json, training_history.csv, roc_curve.csv.
--logs (optional, glob) adds the lowest min trace of each run, read from its PBS log.
Writes topology_runs.csv, topology_summary.csv and topology_{roc,val_auc,loss}.png into --out.
With more than one readout in the runs, each readout gets its own figures: topology_roc_all.png, topology_roc_single.png, ...
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

parser = argparse.ArgumentParser()
parser.add_argument("--runs", default="runs")
parser.add_argument("--pattern", nargs="+", default=["topo6w100_*_s*", "nobs6w100_s*"],
                    help="one or more run-folder globs under --runs")
parser.add_argument("--logs", default=None, help="glob of PBS logs, to read the trace")
parser.add_argument("--out", default="topology_results")
parser.add_argument("--reference", default="ring", help="topology the paired differences are taken against")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

# ---- load every run -----------------------------------------------------------------------
runs = []
summary_paths = sorted({p for pat in args.pattern for p in glob.glob(os.path.join(args.runs, pat, "*", "summary.json"))})
for summary_path in summary_paths:
    run_dir = os.path.dirname(summary_path)
    with open(summary_path) as f:
        s = json.load(f)
    cfg = s["config"]
    # Runs without a beamsplitter layer ("b" missing from circ_seq) are labelled "no-BS", whatever topology they record
    topo_name = cfg["topology"] if "b" in cfg.get("circ_seq", "b") else "no-BS"
    hist_path = os.path.join(run_dir, "training_history.csv")
    roc_path = os.path.join(run_dir, "roc_curve.csv")
    hist = pd.read_csv(hist_path) if os.path.exists(hist_path) else None
    runs.append(dict(
        topology=topo_name, base_topology=topo_name, readout=cfg.get("readout", "all"), seed=cfg["seed"], run_dir=run_dir,
        test_auc=s["roc_auc"], test_acc=s["accuracy"], inv_fpr_50=s["bg_rejection_at_50pct_eff"],
        best_val_auc=hist["val_auc"].max() if hist is not None else np.nan,
        best_epoch=int(hist["val_auc"].idxmax()) + 1 if hist is not None else np.nan,
        epochs_run=len(hist) if hist is not None else np.nan,
        final_train_loss=hist["train_loss"].iloc[-1] if hist is not None else np.nan,
        hist=hist, roc=pd.read_csv(roc_path) if os.path.exists(roc_path) else None,
    ))
if not runs:
    raise SystemExit(f"No runs found under {args.runs}/{args.pattern}")
# With more than one readout in the runs, each (topology, readout) pair is its own group, e.g. "ring-single"
if len({r["readout"] for r in runs}) > 1:
    for r in runs:
        r["topology"] = f'{r["topology"]}-{r["readout"]}'
    if args.reference == "ring":
        args.reference = "ring-all"
df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("hist", "roc")} for r in runs])

# ---- optional: lowest min trace per run, from the PBS logs ----------------------------------
if args.logs:
    trace = {}
    for path in glob.glob(args.logs):
        text = open(path, errors="ignore").read()
        m = re.search(r"topology=([^,\s]+), (?:readout=([^,\s]+), )?seed=(\d+)", text)
        if not m:
            continue
        label = f"{m.group(1)}-{m.group(2)}" if m.group(2) and df.topology.str.contains("-single|-all").any() else m.group(1)
        values = [float(v) for v in re.findall(r"min trace: ([\d.e+-]+)", text)]
        values += [float(v) for v in re.findall(r"Trace min: ([\d.e+-]+)", text)]
        if values:
            trace[(label, int(m.group(3)))] = min(values)
    df["lowest_min_trace"] = [trace.get((t, s), np.nan) for t, s in zip(df.topology, df.seed)]
df = df.sort_values(["topology", "seed"]).reset_index(drop=True)
df.to_csv(os.path.join(args.out, "topology_runs.csv"), index=False)
print("\nPer run:\n", df.drop(columns="run_dir").round(4).to_string(index=False))

# ---- mean +/- std over seeds ---------------------------------------------------------------
metrics = [c for c in ["test_auc", "test_acc", "inv_fpr_50", "best_val_auc", "best_epoch", "lowest_min_trace"] if c in df]
grouped = df.groupby("topology")[metrics]
summary = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std"))
summary["n_seeds"] = df.groupby("topology").size()
summary["test_auc_sem"] = summary["test_auc_std"] / np.sqrt(summary["n_seeds"])
summary.to_csv(os.path.join(args.out, "topology_summary.csv"))
print("\nMean and std over seeds:\n", summary.round(4).to_string())

# ---- paired differences against the reference topology (same seed = same training jets) -------
if args.reference in set(df.topology):
    ref = df[df.topology == args.reference].set_index("seed")["test_auc"]
    print(f"\nTest AUC minus {args.reference}, paired by seed:")
    for topo in sorted(set(df.topology) - {args.reference}):
        other = df[df.topology == topo].set_index("seed")["test_auc"]
        diff = (other - ref).dropna()
        if len(diff) > 1:
            sem = diff.std() / np.sqrt(len(diff))
            t_crit = stats.t.ppf(0.975, len(diff) - 1)  # 4.3 for 3 seeds: few seeds need a big gap
            print(f"  {topo:<15s} mean {diff.mean():+.4f}  +/- {sem:.4f} (sem, n={len(diff)})  "
                  f"-> {'clear at 95%' if abs(diff.mean()) > t_crit * sem else 'not resolved'}")

# ---- plots: one set of figures per readout (all / single) -------------------------------------
# Colours follow the bare topology name, so "ring" has the same colour in every readout's figures.
colors = dict(zip(sorted({r["base_topology"] for r in runs}), plt.cm.tab10.colors))
grid = np.linspace(0, 1, 201)
readouts = sorted({r["readout"] for r in runs})


def make_plots(readout):
    sel = [r for r in runs if r["readout"] == readout]
    sub = df[df.readout == readout]
    topos = sorted({r["base_topology"] for r in sel})
    suffix = f"_{readout}" if len(readouts) > 1 else ""
    tag = f" [readout={readout}]"

    fig, (ax_roc, ax_rej) = plt.subplots(1, 2, figsize=(13, 5.2))
    for topo in topos:
        curves = [np.interp(grid, r["roc"]["fpr"], r["roc"]["tpr"]) for r in sel
                  if r["base_topology"] == topo and r["roc"] is not None]
        if not curves:
            continue
        mean = np.mean(curves, axis=0)
        aucs = sub.loc[sub.base_topology == topo, "test_auc"]
        auc_text = f"AUC = {aucs.mean():.4f} +/- {aucs.std():.4f}" if len(aucs) > 1 else f"AUC = {aucs.iloc[0]:.4f}"
        ax_roc.plot(grid, mean, color=colors[topo], lw=2, label=f"{topo} ({auc_text}, n={len(curves)})")
        ok = (grid > 0) & (mean > 0.1)
        ax_rej.plot(mean[ok], 1.0 / grid[ok], color=colors[topo], lw=2, label=f"{topo} (AUC = {aucs.mean():.4f})")
    ax_roc.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="Mean ROC over seeds" + tag)
    ax_roc.legend(loc="lower right"); ax_roc.grid(alpha=0.3)
    ax_rej.set(xlabel="Signal efficiency (TPR)", ylabel="Background rejection (1/FPR)", yscale="log",
               xlim=(0.1, 1.0), title="Background rejection (from mean ROC)" + tag)
    ax_rej.legend(); ax_rej.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, f"topology_roc{suffix}.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for topo in topos:
        hists = [r["hist"]["val_auc"].to_numpy() for r in sel if r["base_topology"] == topo and r["hist"] is not None]
        if not hists:
            continue
        n = min(len(h) for h in hists)
        stack = np.stack([h[:n] for h in hists])
        x = np.arange(1, n + 1)
        ax.plot(x, stack.mean(0), color=colors[topo], lw=2, label=topo)
    ax.set(xlabel="Epoch", ylabel="Validation AUC", title="Validation AUC, mean over seeds" + tag)
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, f"topology_val_auc{suffix}.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for topo in topos:
        hists = [r["hist"] for r in sel if r["base_topology"] == topo and r["hist"] is not None]
        if not hists:
            continue
        n = min(len(h) for h in hists)
        x = np.arange(1, n + 1)
        for col, style, width in (("train_loss", "--", 1.6), ("val_loss", "-", 2.0)):
            stack = np.stack([h[col].to_numpy()[:n] for h in hists])
            ax.plot(x, stack.mean(0), color=colors[topo], linestyle=style, lw=width,
                    label=f"{topo} ({'train' if col == 'train_loss' else 'val'})")
    ax.set(xlabel="Epoch", ylabel="Loss (binary cross-entropy)",
           title="Train (dashed) and validation (solid) loss, mean over seeds" + tag)
    ax.grid(alpha=0.3); ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, f"topology_loss{suffix}.png"), dpi=200, bbox_inches="tight"); plt.close(fig)


for readout in readouts:
    make_plots(readout)

print(f"\nSaved tables and plots to {args.out}/")