import json
import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score


def plot_selected_runs(save_dir, runs, output_dir=None, save_individual=True):
    """
    Loads training_history.csv, roc_curve.csv, and summary.json for selected runs.

    Args:
        save_dir (str): Base directory containing run folders.
        runs (dict | list): Either a dict mapping `{run_folder_name: "Custom Legend Label"}`
                            or a list of `run_folder_name` strings.
        output_dir (str, optional): Where to save comparison plots.
        save_individual (bool): Whether to save individual summary plots in each run folder.
    """
    if output_dir is None:
        output_dir = os.path.join(save_dir, "comparison_plots")
    os.makedirs(output_dir, exist_ok=True)

    # Normalize input into a {run_id: display_label} dictionary
    run_map = runs if isinstance(runs, dict) else {r: r for r in runs}

    runs_data = []
    for run_id, display_label in run_map.items():
        run_dir = os.path.join(save_dir, run_id)
        summary_path = os.path.join(run_dir, "summary.json")

        if not os.path.exists(summary_path):
            print(f"[Warning] Skipping '{run_id}': summary.json not found in {run_dir}")
            continue

        with open(summary_path, "r") as f:
            summary = json.load(f)

        hist_path = os.path.join(run_dir, "training_history.csv")
        roc_path = os.path.join(run_dir, "roc_curve.csv")

        hist_df = pd.read_csv(hist_path) if os.path.exists(hist_path) else None
        roc_df = pd.read_csv(roc_path) if os.path.exists(roc_path) else None

        runs_data.append({
            "run_dir": run_dir,
            "run_id": run_id,
            "label": display_label,
            "summary": summary,
            "history": hist_df,
            "roc": roc_df,
        })

    if not runs_data:
        print("No valid runs loaded. Check your run folder names and save_dir.")
        return

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(runs_data), 1)))

    # =========================================================================
    # 1. COMBINED LOSS CURVES (Train & Validation Loss)
    # =========================================================================
    fig_loss, ax_loss = plt.subplots(figsize=(9, 5.5))
    has_loss = False

    for idx, run in enumerate(runs_data):
        df = run["history"]
        if df is None:
            continue
        c = colors[idx % len(colors)]
        label = run["label"]

        if "train_loss" in df.columns:
            ax_loss.plot(df["epoch"], df["train_loss"], color=c, linestyle="--", alpha=0.65, label=f"{label} (train)")
            has_loss = True
        if "val_loss" in df.columns:
            ax_loss.plot(df["epoch"], df["val_loss"], color=c, linestyle="-", lw=2, label=f"{label} (val)")
            has_loss = True

    if has_loss:
        ax_loss.set_xlabel("Epoch", fontsize=11)
        ax_loss.set_ylabel("Loss", fontsize=11)
        ax_loss.set_title("Training & Validation Loss Comparison", fontsize=13, fontweight="bold")
        ax_loss.grid(alpha=0.3)
        ax_loss.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
        fig_loss.tight_layout()
        fig_loss.savefig(os.path.join(output_dir, "selected_runs_loss.png"), dpi=200, bbox_inches="tight")
    plt.close(fig_loss)

    # =========================================================================
    # 2. COMBINED ROC CURVES & BACKGROUND REJECTION (1/FPR vs TPR)
    # =========================================================================
    fig_roc, (ax_roc, ax_rej) = plt.subplots(1, 2, figsize=(13.5, 5.5))

    for idx, run in enumerate(runs_data):
        roc_df = run["roc"]
        if roc_df is None:
            continue
        c = colors[idx % len(colors)]
        label = run["label"]
        auc_val = run["summary"].get("roc_auc", np.nan)

        fpr = roc_df["fpr"].to_numpy()
        tpr = roc_df["tpr"].to_numpy()

        ax_roc.plot(fpr, tpr, color=c, lw=2, label=f"{label} (AUC = {auc_val:.4f})")

        valid = (fpr > 0) & (tpr > 0.1)
        ax_rej.plot(tpr[valid], 1.0 / fpr[valid], color=c, lw=2, label=label)

    ax_roc.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1, label="Random (AUC = 0.5000)")
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.05])
    ax_roc.set_xlabel("False Positive Rate (Background Efficiency)", fontsize=11)
    ax_roc.set_ylabel("True Positive Rate (Signal Efficiency)", fontsize=11)
    ax_roc.set_title("ROC Curve Comparison", fontsize=12, fontweight="bold")
    ax_roc.grid(alpha=0.3)
    ax_roc.legend(loc="lower right", fontsize=9)

    ax_rej.set_yscale("log")
    ax_rej.set_xlim([0.1, 1.0])
    ax_rej.set_xlabel("Signal Efficiency (TPR)", fontsize=11)
    ax_rej.set_ylabel("Background Rejection (1 / FPR)", fontsize=11)
    ax_rej.set_title("Background Rejection Comparison", fontsize=12, fontweight="bold")
    ax_rej.grid(True, which="both", alpha=0.3)
    ax_rej.legend(loc="upper right", fontsize=9)

    fig_roc.tight_layout()
    fig_roc.savefig(os.path.join(output_dir, "selected_runs_roc.png"), dpi=200, bbox_inches="tight")
    plt.close(fig_roc)

    # =========================================================================
    # 3. INDIVIDUAL RUN PLOTS (Saved inside each selected run's folder)
    # =========================================================================
    if save_individual:
        for run in runs_data:
            label = run["label"]
            hist_df = run["history"]
            roc_df = run["roc"]
            summary = run["summary"]

            fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

            ax1 = axes[0]
            if hist_df is not None:
                metric_cols = [col for col in hist_df.columns if col != "epoch"]
                for col in metric_cols:
                    style = "--" if col.startswith("val_") else "-"
                    ax1.plot(hist_df["epoch"], hist_df[col], linestyle=style, lw=1.8, label=col)
                ax1.set_xlabel("Epoch")
                ax1.set_ylabel("Value")
                ax1.set_title("Training History")
                ax1.grid(alpha=0.3)
                ax1.legend()

            ax2 = axes[1]
            if roc_df is not None:
                fpr = roc_df["fpr"].to_numpy()
                tpr = roc_df["tpr"].to_numpy()
                auc_val = summary.get("roc_auc", 0.0)
                rej_50 = summary.get("bg_rejection_at_50pct_eff", 0.0)

                ax2.plot(fpr, tpr, lw=2, color="#1f77b4", label=f"AUC = {auc_val:.4f}")
                ax2.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)

                idx_50 = np.argmin(np.abs(tpr - 0.5))
                ax2.scatter(
                    [fpr[idx_50]], [tpr[idx_50]], color="#d62728", zorder=5,
                    label=f"50% TPR (1/FPR = {rej_50:.1f})"
                )

                ax2.set_xlim([0.0, 1.0])
                ax2.set_ylim([0.0, 1.05])
                ax2.set_xlabel("False Positive Rate")
                ax2.set_ylabel("True Positive Rate")
                ax2.set_title("ROC Curve")
                ax2.grid(alpha=0.3)
                ax2.legend(loc="lower right")

            fig.suptitle(f"Run Summary: {label}", fontsize=13, fontweight="bold")
            fig.tight_layout()
            fig.savefig(os.path.join(run["run_dir"], "run_summary_plots.png"), dpi=200)
            plt.close(fig)

    print(f"Plotted {len(runs_data)} runs. Figures saved to: {output_dir}/")


SIGNAL_COLOR = "#257de0"
BACKGROUND_COLOR = "#f47230"


def find_score_files(base_dirs=("results", "runs")):
    """Returns sorted paths of every scores*.csv (written by save_score_files) under base_dirs."""
    found = []
    for base in base_dirs:
        for root, _, files in os.walk(base):
            found += [os.path.join(root, f) for f in files if re.fullmatch(r"scores(_cutoff\d+)?\.csv", f)]
    return sorted(found)


def _score_label(scores_path):
    """Readable name for a scores file, e.g. 'topo6w100_ring_all_s1 / w6_l1_bdrs_ring_all (cutoff 8)'."""
    run_dir = os.path.dirname(scores_path)
    parent = os.path.basename(os.path.dirname(run_dir))
    name = os.path.basename(run_dir) if parent in ("results", "runs", "") else f"{parent} / {os.path.basename(run_dir)}"
    m = re.search(r"cutoff(\d+)", os.path.basename(scores_path))
    return name + (f" (cutoff {m.group(1)})" if m else "")


def _plot_split_distributions(ax, df, column, edges, show_train=True):
    """Signal vs background histograms of one score column: test as filled steps, train as dots."""
    test = df[df["split"] == "test"]
    train = df[df["split"] == "train"]
    centers = 0.5 * (edges[1:] + edges[:-1])
    width = edges[1] - edges[0]
    for lab, name, color in ((1, "Signal", SIGNAL_COLOR), (0, "Background", BACKGROUND_COLOR)):
        vals = test.loc[test["label"] == lab, column].to_numpy()
        ax.hist(vals, bins=edges, density=True, histtype="stepfilled", color=color, alpha=0.25)
        ax.hist(vals, bins=edges, density=True, histtype="step", color=color, lw=2, label=f"{name} (test)")
        if show_train and len(train):
            tv = train.loc[train["label"] == lab, column].to_numpy()
            counts, _ = np.histogram(tv, bins=edges)
            norm = max(counts.sum(), 1) * width
            ks_p = ks_2samp(vals, tv).pvalue if len(vals) and len(tv) else np.nan
            ax.errorbar(centers, counts / norm, yerr=np.sqrt(counts) / norm, fmt="o", ms=4,
                        color=color, elinewidth=1, label=f"{name} (train), KS p = {ks_p:.2f}")


def plot_score_distributions(scores_path, label=None, output_path=None, n_bins=25):
    """
    Signal vs background score plots for one scores*.csv (columns split, label, logit, prob).

    Left: sigmoid output; right: raw logit (spreads out scores bunched near 0 or 1).
    Test jets are filled histograms; train jets, when present, are dots with Poisson errors
    and a KS-test p-value per class (a small p-value hints at overtraining).
    Saves score_distribution{suffix}.png next to the CSV unless output_path is given.
    """
    df = pd.read_csv(scores_path)
    label = label or _score_label(scores_path)
    test = df[df["split"] == "test"]
    auc = roc_auc_score(test["label"], test["prob"]) if test["label"].nunique() == 2 else np.nan

    fig, (ax_p, ax_l) = plt.subplots(1, 2, figsize=(13, 5))
    _plot_split_distributions(ax_p, df, "prob", np.linspace(0, 1, n_bins + 1))
    ax_p.set_xlim(0, 1)
    ax_p.set_xlabel("Classifier output (sigmoid probability)", fontsize=11)
    ax_p.set_title("Score", fontsize=12, fontweight="bold")

    lo, hi = np.percentile(df["logit"], [0.5, 99.5])
    _plot_split_distributions(ax_l, df, "logit", np.linspace(lo, hi, n_bins + 1))
    ax_l.axvline(0, color="gray", ls="--", lw=1)
    ax_l.set_xlabel("Logit", fontsize=11)
    ax_l.set_title("Logit", fontsize=12, fontweight="bold")

    for ax in (ax_p, ax_l):
        ax.set_ylabel("Normalised density", fontsize=11)
        ax.grid(alpha=0.3)
    ax_p.legend(loc="upper center", fontsize=8.5)

    n_sig, n_bkg = int((test["label"] == 1).sum()), int((test["label"] == 0).sum())
    fig.suptitle(f"{label}\ntest AUC = {auc:.4f}  |  test jets: {n_sig} signal, {n_bkg} background",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    if output_path is None:
        suffix = os.path.basename(scores_path)[len("scores"):-len(".csv")]
        output_path = os.path.join(os.path.dirname(scores_path), f"score_distribution{suffix}.png")
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_all_score_distributions(base_dirs=("results", "runs"), output_dir="results/comparison_plots", n_bins=25):
    """
    Makes plot_score_distributions for every run with a scores*.csv, plus one overview grid
    (test sigmoid output per run) saved as all_runs_score_distributions.png in output_dir.
    """
    paths = find_score_files(base_dirs)
    if not paths:
        print(f"No scores*.csv found under {base_dirs}")
        return
    for path in paths:
        print(f"  {plot_score_distributions(path, n_bins=n_bins)}")

    os.makedirs(output_dir, exist_ok=True)
    ncols = 3
    nrows = int(np.ceil(len(paths) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.6 * nrows), squeeze=False)
    edges = np.linspace(0, 1, n_bins + 1)
    for ax, path in zip(axes.flat, paths):
        df = pd.read_csv(path)
        test = df[df["split"] == "test"]
        _plot_split_distributions(ax, df, "prob", edges, show_train=False)
        auc = roc_auc_score(test["label"], test["prob"]) if test["label"].nunique() == 2 else np.nan
        ax.set_title(f"{_score_label(path)}\nAUC = {auc:.4f}", fontsize=8.5)
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(paths):]:
        ax.set_visible(False)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Classifier output")
    for ax in axes[:, 0]:
        ax.set_ylabel("Normalised density")
    fig.tight_layout()
    fig.suptitle("Signal vs background test scores, all runs", fontsize=14, fontweight="bold", y=1.0, va="bottom")
    out = os.path.join(output_dir, "all_runs_score_distributions.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plotted {len(paths)} score files. Overview: {out}")


if __name__ == "__main__":
    # Map each run folder name to the exact legend label you want displayed
    runs_to_plot = {
        "w3_l2_br_ring_all": "3 Modes, 2 Layers (Ring, Homodyne)"
    }

    plot_selected_runs(save_dir="results", runs=runs_to_plot)

    # Signal vs background score plots for every run that has scores*.csv
    plot_all_score_distributions(base_dirs=("results", "runs"))
