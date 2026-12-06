"""Re-evaluate a trained run's saved weights at several Fock cutoffs.

Usage: python reeval_cutoffs.py RUN_DIR [--cutoffs 8 10 12]
RUN_DIR holds summary.json and weights.npz written by q_circuit.py.
Run it with the same q_circuit.py that trained the model.
"""
import argparse
import json
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, roc_auc_score

from q_circuit import build_steps, initialize_model, load_dataset, predict_logits

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
parser.add_argument("--cutoffs", type=int, nargs="+", default=[8, 10, 12])
args = parser.parse_args()

with open(os.path.join(args.run_dir, "summary.json")) as f:
    config = json.load(f)["config"]
weights = np.load(os.path.join(args.run_dir, "weights.npz"))

_, (x_val, y_val), (x_test, y_test) = load_dataset(config)  # same seed -> same jets

for cutoff in args.cutoffs:
    config["cutoff_dim"] = cutoff
    params, readout_layer = initialize_model(config)
    for name, var in params.items():
        var.assign(weights[name])
    if readout_layer is not None:
        readout_layer.set_weights([weights["dense_kernel"], weights["dense_bias"]])

    _, infer = build_steps(config, params, readout_layer, None, None)
    print(f"\n##### cutoff {cutoff}: the 'min trace' lines below are per batch #####", flush=True)
    results = {}
    for split, x, y in (("val", x_val, y_val), ("test", x_test, y_test)):
        probs = tf.sigmoid(predict_logits(x, config["batch_size"], infer)).numpy().ravel()
        results[split] = (roc_auc_score(y.ravel(), probs),
                          accuracy_score(y.ravel(), (probs >= 0.5).astype(int)))
    print(f"RESULT cutoff {cutoff}: "
          f"val AUC {results['val'][0]:.4f} acc {results['val'][1]:.3f} | "
          f"test AUC {results['test'][0]:.4f} acc {results['test'][1]:.3f}", flush=True)
