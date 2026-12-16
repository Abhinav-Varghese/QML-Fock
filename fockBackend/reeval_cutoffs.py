"""Re-evaluate a trained run's saved weights at several Fock cutoffs.

Usage: python reeval_cutoffs.py RUN_DIR [--cutoffs 8 10 12] [--save_scores]
RUN_DIR holds summary.json and weights.npz written by q_circuit.py.
--save_scores writes scores_cutoff{N}.csv and score_histogram_cutoff{N}.csv into RUN_DIR
(train and test jets) for signal vs background plots. To get them for an old run at its
training cutoff, pass that cutoff alone, e.g. --cutoffs 6 --save_scores.
Run it with the same q_circuit.py that trained the model. Runs trained before 2026-12-09
used data_loader with N_CONSTITUENTS = 8 (now 6): pass --n_constituents 8 for those.
Check that the printed test AUC matches roc_auc in summary.json.
"""
import argparse
import json
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, roc_auc_score

from data_loader import TTBarZJetsData
from q_circuit import build_steps, initialize_model, load_dataset, predict_logits, save_score_files

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
parser.add_argument("--cutoffs", type=int, nargs="+", default=[8, 10, 12])
parser.add_argument("--save_scores", action="store_true",
                    help="Also write per-jet score CSVs for each cutoff into RUN_DIR")
parser.add_argument("--n_constituents", type=int, default=None,
                    help="Override data_loader's jet constituent cut (8 for runs before 2026-12-09)")
args = parser.parse_args()
if args.n_constituents is not None:
    TTBarZJetsData.N_CONSTITUENTS = args.n_constituents

with open(os.path.join(args.run_dir, "summary.json")) as f:
    summary = json.load(f)
config = summary["config"]
trained_cutoff = config["cutoff_dim"]
weights = np.load(os.path.join(args.run_dir, "weights.npz"))

(x_train, y_train), (x_val, y_val), (x_test, y_test) = load_dataset(config)  # same seed -> same jets

for cutoff in args.cutoffs:
    config["cutoff_dim"] = cutoff
    params, readout_layer = initialize_model(config)
    for name, var in params.items():
        var.assign(weights[name])
    if readout_layer is not None:
        readout_layer.set_weights([weights["dense_kernel"], weights["dense_bias"]])

    _, infer = build_steps(config, params, readout_layer, None, None)
    print(f"\n##### cutoff {cutoff}: the 'min trace' lines below are per batch #####", flush=True)
    results, logits = {}, {}
    for split, x, y in (("val", x_val, y_val), ("test", x_test, y_test)):
        logits[split] = predict_logits(x, config["batch_size"], infer)
        probs = tf.sigmoid(logits[split]).numpy().ravel()
        results[split] = (roc_auc_score(y.ravel(), probs),
                          accuracy_score(y.ravel(), (probs >= 0.5).astype(int)))
    # Scores are only kept if they reproduce the run: at the training cutoff the test AUC
    # must equal summary.json's (else the data or circuit code differ from training)
    reproduced = cutoff != trained_cutoff or abs(results["test"][0] - summary["roc_auc"]) < 1e-3
    if args.save_scores and not reproduced:
        print(f"WARNING cutoff {cutoff}: test AUC {results['test'][0]:.4f} != summary.json "
              f"{summary['roc_auc']:.4f}; scores NOT saved", flush=True)
    elif args.save_scores:
        train_logits = predict_logits(x_train, config["batch_size"], infer)
        save_score_files(args.run_dir,
                         [("test", y_test, logits["test"]), ("train", y_train, train_logits)],
                         suffix=f"_cutoff{cutoff}")
    print(f"RESULT cutoff {cutoff}: "
          f"val AUC {results['val'][0]:.4f} acc {results['val'][1]:.3f} | "
          f"test AUC {results['test'][0]:.4f} acc {results['test'][1]:.3f}", flush=True)
