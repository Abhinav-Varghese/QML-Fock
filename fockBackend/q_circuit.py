import argparse
import csv
import json
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import strawberryfields as sf
import tensorflow as tf
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from strawberryfields.ops import BSgate, Dgate, Rgate, Sgate

from data_loader import TTBarZJetsData

tf.get_logger().setLevel("ERROR")


# ==============================================================================
# 0. TIMING
# ==============================================================================

TIMES = defaultdict(float)
# Trace of the states simulated since the last epoch summary (min over jets, sum and count for the mean)
TRACE = {"min": 1.0, "sum": 0.0, "n": 0}


@contextmanager
def timed(name):
    """Adds the wall time of the enclosed block to TIMES[name]."""
    start = time.perf_counter()
    try:
        yield
    finally:
        TIMES[name] += time.perf_counter() - start


def report_times(label):
    """Prints the times accumulated since the last report, then clears them."""
    print(f"[timing] {label}", flush=True)
    for name, seconds in sorted(TIMES.items(), key=lambda item: -item[1]):
        print(f"    {name:<28s}{seconds:10.2f} s", flush=True)
    TIMES.clear()


def time_backend_gates(backend):
    """Wraps the backend's gate methods so each gate type is timed in the forward pass."""
    def wrap(name, method):
        def wrapper(*args, **kwargs):
            with timed(f"  gate: {name}"):
                return method(*args, **kwargs)
        return wrapper

    for name in ("displacement", "squeeze", "rotation", "beamsplitter"):
        setattr(backend, name, wrap(name, getattr(backend, name)))


def x_expectations(ket, n_wires):
    """<x> for every wire straight from the batched state vector (batch, c, ..., c).

    <x> = sqrt(2 * hbar) * Re sum_n sqrt(n+1) conj(psi_n) psi_{n+1}
    This avoids building the full density matrix.
    """
    cutoff = ket.shape[1]
    sqrt_n = tf.cast(tf.sqrt(tf.range(1, cutoff, dtype=tf.float64)), ket.dtype)
    features = []
    for wire in range(n_wires):
        # Move this wire to the last axis and flatten all the others
        others = [axis for axis in range(1, n_wires + 1) if axis != wire + 1]
        psi = tf.reshape(tf.transpose(ket, [0, *others, wire + 1]), [ket.shape[0], -1, cutoff])
        overlap = tf.reduce_sum(tf.math.conj(psi[:, :, :-1]) * psi[:, :, 1:] * sqrt_n, axis=[1, 2])
        features.append(np.sqrt(2.0 * sf.hbar) * tf.math.real(overlap))
    return tf.cast(tf.stack(features, axis=1), tf.float32)


# ==============================================================================
# 1. ARGUMENTS & TOPOLOGY
# ==============================================================================

def parse_terminal_args():
    """Catches hyperparameters and circuit architecture flags from the HPC terminal."""
    parser = argparse.ArgumentParser(description="CV-QML Particle Physics Training & Evaluation")

    # Circuit architecture
    parser.add_argument("--n_wires", type=int, default=3,
                        help="Number of qumodes/particles per event")
    parser.add_argument("--num_layers", type=int, default=3,
                        help="Number of data re-uploading layers")
    parser.add_argument("--circ_seq", type=str, default="bdrs",
                        help="Variational gate sequence (e.g., 'br', 'bsr', 'dbr'). "
                             "'b' = trainable beamsplitters, 'e' = fixed 50:50 beamsplitters")
    parser.add_argument("--topology", type=str, default="ladder",
                        choices=["ladder", "ring", "all-to-all", "interferometer"],
                        help="Beamsplitter entanglement topology")
    parser.add_argument("--readout", type=str, default="all",
                        choices=["single", "all"],
                        help="Homodyne readout: wire 0 only ('single') or all wires + Dense ('all')")

    # Training & simulator
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate")
    parser.add_argument("--cutoff_dim", type=int, default=4,
                        help="Fock space photon cutoff dimension")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="results",
                        help="Directory to save metrics, weights, and ROC points")
    parser.add_argument("--patience", type=int, default=5,
                        help="Epochs to wait for val_auc improvement before stopping")
    parser.add_argument("--min_delta", type=float, default=1e-4,
                        help="Minimum val_auc increase to qualify as an improvement")

    # Dataset
    parser.add_argument("--dataset_path", type=str,
                        default="/rds/general/user/av523/home/projects/myproject/data/QMLoutputs/TTBar_+ZJetsToNuNU_flat_merged.h5",
                        help="Path to the merged HDF5 jet dataset")
    parser.add_argument("--train_samples", type=int, default=2000,
                        help="Total supervised training jets (split 50/50 sig/bkg)")
    parser.add_argument("--val_samples", type=int, default=1000,
                        help="Total validation jets (split 50/50 sig/bkg)")
    parser.add_argument("--test_samples", type=int, default=1000,
                        help="Total test jets (split 50/50 sig/bkg)")
    parser.add_argument("--d_mult", type=float, default=1.0,
                        help="Displacement scaling multiplier for pt_frac")
    parser.add_argument("--s_mult", type=float, default=1.0,
                        help="Squeezing scaling multiplier for eta")

    # Photon-number protection (both off by default)
    parser.add_argument("--s_max", type=float, default=0.0,
                        help="Soft limit on every squeezing magnitude: r = s_max*tanh(w/s_max). "
                             "0 = off. Squeezing in dB is about 8.69*r")
    parser.add_argument("--trace_penalty", type=float, default=0.0,
                        help="Weight lambda of a loss term lambda*mean(1 - trace) that keeps the "
                             "state inside the Fock cutoff. 0 = off")

    return vars(parser.parse_args())


def get_bs_pairs(n_wires, topology):
    """Returns a list of (wire1, wire2) tuples for the chosen topology."""
    if topology == "ladder":
        return [(i, i + 1) for i in range(n_wires - 1)]
    if topology == "ring":
        return [(i, (i + 1) % n_wires) for i in range(n_wires)]
    if topology == "all-to-all":
        return [(i, j) for i in range(n_wires) for j in range(i + 1, n_wires)]
    if topology == "interferometer":
        # Clements rectangular mesh: n_wires alternating layers of nearest-neighbour
        # beamsplitters on even then odd pairs, n(n-1)/2 in total. With the BSgate
        # phases plus an 'r' layer this can realise any n-mode passive unitary.
        return [(i, i + 1)
                for layer in range(n_wires)
                for i in range(layer % 2, n_wires - 1, 2)]
    raise ValueError(f"Unknown topology: {topology}")


# ==============================================================================
# 2. DATA
# ==============================================================================

def load_dataset(config):
    """Returns (x, y) float32 arrays for train, val and test."""
    cfg = SimpleNamespace(
        circuit=SimpleNamespace(wires=config["n_wires"]),
        data=SimpleNamespace(
            dataset_path=config["dataset_path"],
            train_num_samples=config["train_samples"],
            val_num_samples=config["val_samples"],
            test_num_samples=config["test_samples"],
            d_mult=config["d_mult"],
            s_mult=config["s_mult"],
        ),
    )
    data_handler = TTBarZJetsData(cfg)
    x_train, y_train, x_val, y_val, x_test, y_test = data_handler.createSupervisedDatasets(
        np.random.default_rng(config["seed"])
    )
    data_handler.free_raw_data()

    def prepare(x, y):
        return x.astype(np.float32), y.reshape(-1, 1).astype(np.float32)

    return prepare(x_train, y_train), prepare(x_val, y_val), prepare(x_test, y_test)


# ==============================================================================
# 3. MODEL
# ==============================================================================

def initialize_model(config):
    """Creates the trainable gate weights and the optional dense readout."""
    n_wires = config["n_wires"]
    circ_seq = config["circ_seq"].lower()
    shape_single = (config["num_layers"], n_wires)
    shape_pairs = (config["num_layers"], len(get_bs_pairs(n_wires, config["topology"])))

    def weight(name, shape, stddev=0.1):
        return tf.Variable(tf.random.normal(shape, stddev=stddev), name=name)

    # Data encoding weights
    params = {
        "enc_d_pt": weight("enc_d_pt", shape_single, 0.005),
        "enc_d_eta": weight("enc_d_eta", shape_single),
        "enc_s_mag": weight("enc_s_mag", shape_single, 0.05),
        "enc_s_phi": weight("enc_s_phi", shape_single),
    }

    # Variational weights, only for the gates in circ_seq
    gate_weights = {
        "b": [("var_b_theta", shape_pairs), ("var_b_phi", shape_pairs)],
        "r": [("var_r_angle", shape_single)],
        "s": [("var_s_mag", shape_single), ("var_s_phi", shape_single)],
        "d": [("var_d_mag", shape_single), ("var_d_phi", shape_single)],
    }
    for gate, specs in gate_weights.items():
        if gate in circ_seq:
            for name, shape in specs:
                params[name] = weight(name, shape)

    readout_layer = None
    if config["readout"] == "all":
        readout_layer = tf.keras.layers.Dense(1, name="classical_readout")
        readout_layer.build(input_shape=(None, n_wires))

    return params, readout_layer


# ==============================================================================
# 4. CIRCUIT, TRAINING STEP & INFERENCE
# ==============================================================================

def build_steps(config, params, readout_layer, optimizer, loss_fn):
    """Returns the training and inference functions, sharing one sf.Engine."""
    n_wires = config["n_wires"]
    batch_size = config["batch_size"]
    circ_seq = config["circ_seq"].lower()
    bs_pairs = get_bs_pairs(n_wires, config["topology"])

    eng = sf.Engine(
        "tf",
        backend_options={"cutoff_dim": config["cutoff_dim"], "batch_size": batch_size},
    )

    time_backend_gates(eng.backend)

    trainable_vars = list(params.values())
    if readout_layer is not None:
        trainable_vars += readout_layer.trainable_variables

    def squeeze_r(w):
        """Squeezing magnitude from a raw weight, softly limited when --s_max > 0."""
        s_max = config.get("s_max", 0.0)
        return s_max * tf.tanh(w / s_max) if s_max > 0 else w

    def apply_encoding(x_batch, layer):
        """Displacement then squeezing; features are [eta, pt, phi]."""
        d_r = params["enc_d_pt"][layer] * x_batch[:, :, 1]
        d_phi = params["enc_d_eta"][layer] * x_batch[:, :, 0]
        s_r = tf.broadcast_to(squeeze_r(params["enc_s_mag"][layer]), [batch_size, n_wires])
        s_phi = params["enc_s_phi"][layer] * x_batch[:, :, 2]

        for wire in range(n_wires):
            Dgate(d_r[:, wire], d_phi[:, wire]) | wire
            Sgate(s_r[:, wire], s_phi[:, wire]) | wire

    def apply_variational(q, layer):
        for gate in circ_seq:
            if gate == "b":
                for idx, (w1, w2) in enumerate(bs_pairs):
                    BSgate(params["var_b_theta"][layer, idx],
                           params["var_b_phi"][layer, idx]) | (q[w1], q[w2])
            elif gate == "e":
                # Fixed 50:50 (maximally entangling) beamsplitter, no trainable weights
                for w1, w2 in bs_pairs:
                    BSgate(np.pi / 4, 0.0) | (q[w1], q[w2])
            elif gate == "r":
                for i in range(n_wires):
                    Rgate(params["var_r_angle"][layer, i]) | q[i]
            elif gate == "s":
                for i in range(n_wires):
                    Sgate(squeeze_r(params["var_s_mag"][layer, i]), params["var_s_phi"][layer, i]) | q[i]
            elif gate == "d":
                for i in range(n_wires):
                    Dgate(params["var_d_mag"][layer, i], params["var_d_phi"][layer, i]) | q[i]
            else:
                raise ValueError(f"Unsupported variational gate: '{gate}'")

    def run_circuit(x_batch):
        """Returns (logits, trace of each state in the batch)."""
        with timed("build program"):
            prog = sf.Program(n_wires)
            with prog.context as q:
                for layer in range(config["num_layers"]):
                    apply_encoding(x_batch, layer)
                    apply_variational(q, layer)

        # Clear the previous batch's state (not possible before the first run)
        with timed("engine reset"):
            if eng.run_progs:
                eng.reset()
        with timed("simulate (total)"):
            state = eng.run(prog).state
        with timed("trace check"):
            trace = tf.math.real(state.trace())
            TRACE["min"] = min(TRACE["min"], float(tf.reduce_min(trace)))
            TRACE["sum"] += float(tf.reduce_sum(trace))
            TRACE["n"] += int(trace.shape[0])
            if config.get("trace_each_batch", False):
                tf.print("min trace:", tf.reduce_min(trace), "mean trace:", tf.reduce_mean(trace))

        with timed("readout"):
            n_read = 1 if config["readout"] == "single" else n_wires
            features = x_expectations(state.ket(), n_wires)[:, :n_read]
        if config["readout"] == "single":
            return features, trace
        return readout_layer(features), trace

    def forward(x_batch):
        return run_circuit(x_batch)[0]

    def train_step(x_batch, y_batch):
        with tf.GradientTape() as tape:
            with timed("forward (total)"):
                logits, trace = run_circuit(x_batch)
                loss = loss_fn(y_batch, logits)  # reported loss: no penalty term
                total = loss + config.get("trace_penalty", 0.0) * tf.reduce_mean(1.0 - trace)
        with timed("gradient (backward)"):
            gradients = tape.gradient(total, trainable_vars)
        with timed("optimizer step"):
            optimizer.apply_gradients(zip(gradients, trainable_vars))
        return loss

    return train_step, forward


def predict_logits(x_data, batch_size, infer_batch):
    """Batched inference, zero-padding the last batch to the engine's batch size."""
    all_logits = []
    for start in range(0, len(x_data), batch_size):
        x_batch = x_data[start:start + batch_size]
        actual_len = len(x_batch)
        if actual_len < batch_size:
            x_batch = np.pad(x_batch, ((0, batch_size - actual_len), (0, 0), (0, 0)))
        logits = infer_batch(tf.convert_to_tensor(x_batch, dtype=tf.float32)).numpy()
        all_logits.append(logits[:actual_len])
    return np.concatenate(all_logits, axis=0)


# ==============================================================================
# 5. EVALUATION
# ==============================================================================

def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_score_files(run_dir, split_outputs, suffix=""):
    """Writes per-jet scores and a binned test histogram for signal vs background plots.

    split_outputs: list of (split name, labels, logits). The train split, when given,
    lets test and train be overlaid (overtraining check). Label 1 = signal, 0 = background.
    Writes scores{suffix}.csv and score_histogram{suffix}.csv (from the 'test' split).
    """
    score_rows = []
    for split, y_split, split_logits in split_outputs:
        split_probs = tf.sigmoid(split_logits).numpy().ravel()
        score_rows += [[split, int(label), float(logit), float(prob)]
                       for label, logit, prob in zip(np.ravel(y_split), np.ravel(split_logits), split_probs)]
    write_csv(os.path.join(run_dir, f"scores{suffix}.csv"), ["split", "label", "logit", "prob"], score_rows)

    y_test, test_logits = next((y, l) for split, y, l in split_outputs if split == "test")
    probs = tf.sigmoid(test_logits).numpy().ravel()
    y_true = np.ravel(y_test)
    edges = np.linspace(0.0, 1.0, 51)
    n_sig, _ = np.histogram(probs[y_true == 1], bins=edges)
    n_bkg, _ = np.histogram(probs[y_true == 0], bins=edges)
    width = edges[1] - edges[0]
    write_csv(
        os.path.join(run_dir, f"score_histogram{suffix}.csv"),
        ["bin_low", "bin_high", "n_signal", "n_background", "density_signal", "density_background"],
        zip(edges[:-1], edges[1:], n_sig, n_bkg,
            n_sig / max(n_sig.sum(), 1) / width, n_bkg / max(n_bkg.sum(), 1) / width),
    )


def evaluate_and_save_results(x_test, y_test, x_train, y_train, history, config, params, readout_layer, infer_batch):
    """Computes test metrics and saves weights, summary, history, ROC points and per-jet scores."""
    run_id = (
        f"w{config['n_wires']}_l{config['num_layers']}_"
        f"{config['circ_seq']}_{config['topology']}_{config['readout']}"
    )
    run_dir = os.path.join(config["save_dir"], run_id)
    os.makedirs(run_dir, exist_ok=True)

    logits = predict_logits(x_test, config["batch_size"], infer_batch)
    probs = tf.sigmoid(logits).numpy().ravel()
    y_true = y_test.ravel()

    auc_score = roc_auc_score(y_true, probs)
    acc = accuracy_score(y_true, (probs >= 0.5).astype(int))
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    idx_50 = np.argmin(np.abs(tpr - 0.5))
    bg_rejection_50 = 1.0 / max(fpr[idx_50], 1e-6)

    weights = {k: v.numpy() for k, v in params.items()}
    if readout_layer is not None:
        weights["dense_kernel"], weights["dense_bias"] = readout_layer.get_weights()
    np.savez(os.path.join(run_dir, "weights.npz"), **weights)

    summary = {
        "run_id": run_id,
        "roc_auc": float(auc_score),
        "accuracy": float(acc),
        "bg_rejection_at_50pct_eff": float(bg_rejection_50),
        "config": config,
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=4)

    write_csv(
        os.path.join(run_dir, "training_history.csv"),
        ["epoch", *history],
        [[epoch, *values] for epoch, values in enumerate(zip(*history.values()), start=1)],
    )
    write_csv(
        os.path.join(run_dir, "roc_curve.csv"),
        ["fpr", "tpr", "threshold"],
        zip(fpr, tpr, thresholds),
    )

    train_logits = predict_logits(x_train, config["batch_size"], infer_batch)
    save_score_files(run_dir, [("test", y_test, logits), ("train", y_train, train_logits)])

    print("\n==================================================")
    print(f"FINAL EVALUATION [{run_id}]")
    print(f"  ROC AUC Score      : {auc_score:.4f}")
    print(f"  Accuracy           : {acc:.4f}")
    print(f"  1/FPR @ 50% TPR    : {bg_rejection_50:.2f}")
    print(f"  Artifacts saved to : {run_dir}/")
    print("==================================================\n")


# ==============================================================================
# 6. MAIN
# ==============================================================================

def main():
    config = parse_terminal_args()
    np.random.seed(config["seed"])
    tf.random.set_seed(config["seed"])
    run_start = time.time()
    print(f"--- Starting HPC Run with Config: {json.dumps(config)} ---", flush=True)

    with timed("load data"):
        (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_dataset(config)
    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(buffer_size=len(x_train), seed=config["seed"])
        .batch(config["batch_size"], drop_remainder=True)  # engine needs a fixed batch size
    )

    params, readout_layer = initialize_model(config)
    optimizer = tf.keras.optimizers.Adam(learning_rate=config["lr"])
    loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    train_step, infer_batch = build_steps(config, params, readout_layer, optimizer, loss_fn)

    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_val_auc = -1.0
    best_snapshot = None
    wait = 0

    for epoch in range(1, config["epochs"] + 1):
        t0 = time.time()
        TRACE.update(min=1.0, sum=0.0, n=0)
        batch_losses = []
        for step, (x, y) in enumerate(train_ds, start=1):
            with timed("train step (total)"):
                batch_losses.append(float(train_step(x, y)))
        train_loss = float(np.mean(batch_losses))

        with timed("validation (total)"):
            val_logits = predict_logits(x_val, config["batch_size"], infer_batch)
        val_loss = float(loss_fn(y_val, val_logits))
        val_auc = float(roc_auc_score(y_val.ravel(), tf.sigmoid(val_logits).numpy().ravel()))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)
        print(
            f"Epoch {epoch:02d}/{config['epochs']:02d} [{time.time() - t0:.1f}s] | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f} | "
            f"Trace min: {TRACE['min']:.4f} mean: {TRACE['sum'] / max(TRACE['n'], 1):.4f}",
            flush=True,
        )

        if val_auc > best_val_auc + config["min_delta"]:
            best_val_auc = val_auc
            wait = 0
            best_snapshot = (
                {k: v.numpy().copy() for k, v in params.items()},
                readout_layer.get_weights() if readout_layer is not None else None,
            )
        else:
            wait += 1
            if wait >= config["patience"]:
                print(f"Early stopping triggered at epoch {epoch:02d}.", flush=True)
                break

    # Restore the best checkpoint before the test evaluation
    if best_snapshot is not None:
        best_params, best_dense = best_snapshot
        for name, value in best_params.items():
            params[name].assign(value)
        if best_dense is not None:
            readout_layer.set_weights(best_dense)

    with timed("test evaluation (total)"):
        evaluate_and_save_results(x_test, y_test, x_train, y_train, history, config, params, readout_layer, infer_batch)
    print(f"Total wall time: {time.time() - run_start:.0f} s", flush=True)
    report_times("whole run (summed over all batches and epochs)")


if __name__ == "__main__":
    main()