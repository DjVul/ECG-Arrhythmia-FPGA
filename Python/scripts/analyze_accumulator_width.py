"""
Analyze accumulator widths for the quantized ECG CNN.

Measures:
1. Observed accumulator range on DS2_test.npz.
2. Conservative theoretical bound for every output channel, assuming
   every input element can independently reach the full INT16 range
   (or 0..q_max after ReLU).

Theoretical bound:
    max_abs_acc <= input_abs_max * sum(abs(weights)) + abs(bias)

This is a conservative bound, not an estimate of typical operation.
All accumulators in this reference analysis use NumPy INT64.
"""

import json
from pathlib import Path

import numpy as np


# ------------------------------------------------------------
# PATHS AND SETTINGS
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_DIR = SCRIPT_DIR.parent

QUANT_DIR = PYTHON_DIR / "models" / "quantized_int16"
QUANT_PATH = QUANT_DIR / "ecg_cnn_int16.npz"
METADATA_PATH = QUANT_DIR / "quantization_metadata.json"
DATASET_PATH = PYTHON_DIR / "data" / "MIT-BIH" / "DS2_test.npz"

BATCH_SIZE = 128


# ------------------------------------------------------------
# DATASET
# ------------------------------------------------------------

def load_dataset(path):
    data = np.load(path)

    x_key = "X" if "X" in data.files else None
    if x_key is None:
        candidates = [k for k in data.files
                      if k.lower() in ("x_test", "x_data", "features")]
        if len(candidates) == 1:
            x_key = candidates[0]

    if x_key is None:
        raise KeyError(
            f"Could not identify input array in {path}. "
            f"Available arrays: {data.files}"
        )

    X = data[x_key].astype(np.float32)

    if X.ndim == 2:
        X = X[:, np.newaxis, :]

    return X


# ------------------------------------------------------------
# INTEGER OPERATIONS (same arithmetic as integer_inference.py)
# ------------------------------------------------------------

def quantize_tensor(x, scale, q_min, q_max):
    q = np.rint(x / scale)
    return np.clip(q, q_min, q_max).astype(np.int16)


def requantize_accumulator(acc, input_scale, weight_scales,
                           output_scale, q_min, q_max):
    multiplier = (
        input_scale * np.asarray(weight_scales, dtype=np.float64)
        / output_scale
    )

    shape = (1, len(multiplier)) + (1,) * (acc.ndim - 2)
    multiplier = multiplier.reshape(shape)

    output = np.rint(acc.astype(np.float64) * multiplier)
    return np.clip(output, q_min, q_max).astype(np.int16)


def integer_conv1d(x, weights, bias, stride=1, padding=0):
    if padding:
        x = np.pad(
            x,
            ((0, 0), (0, 0), (padding, padding)),
            mode="constant"
        )

    kernel_size = weights.shape[2]
    windows = np.lib.stride_tricks.sliding_window_view(
        x, kernel_size, axis=2
    )[:, :, ::stride, :]

    acc = np.einsum(
        "nclk,ock->nol",
        windows.astype(np.int64),
        weights.astype(np.int64),
        optimize=True
    )

    acc += bias.astype(np.int64)[np.newaxis, :, np.newaxis]
    return acc


def integer_linear(x, weights, bias):
    acc = x.astype(np.int64) @ weights.astype(np.int64).T
    acc += bias.astype(np.int64)[np.newaxis, :]
    return acc


def maxpool1d_int(x):
    n, c, length = x.shape
    x = x[:, :, :length - (length % 2)]
    return x.reshape(n, c, -1, 2).max(axis=3)


# ------------------------------------------------------------
# ACCUMULATOR WIDTH CALCULATIONS
# ------------------------------------------------------------

def signed_bits_required(max_abs_value):
    """
    Conservative signed two's-complement width for a symmetric
    range [-max_abs_value, +max_abs_value].
    """
    value = int(max_abs_value)
    bits = 1

    while value > (2 ** (bits - 1) - 1):
        bits += 1

    return bits


def theoretical_bound(weights, biases, input_abs_max):
    """
    Per-output-channel conservative bound:
        input_abs_max * sum(abs(weights)) + abs(bias)

    Works for Conv1d and Linear because output channels are axis 0.
    """
    weights_abs_sum = np.sum(
        np.abs(weights.astype(np.int64)).reshape(weights.shape[0], -1),
        axis=1,
        dtype=np.int64
    )

    bias_abs = np.abs(biases.astype(np.int64))

    channel_bounds = (
        int(input_abs_max) * weights_abs_sum + bias_abs
    )

    return channel_bounds


def print_layer_result(name, observed_max, observed_channel,
                       bounds, bound_channel):
    observed_bits = signed_bits_required(observed_max)
    theoretical_max = int(np.max(bounds))
    theoretical_bits = signed_bits_required(theoretical_max)

    print(f"\n{name}")
    print("-" * 72)
    print(f"Observed max |accumulator| : {observed_max:,}")
    print(f"Observed output channel    : {observed_channel}")
    print(f"Observed signed width      : {observed_bits} bits")
    print()
    print(f"Theoretical max |acc|      : {theoretical_max:,}")
    print(f"Theoretical output channel : {bound_channel}")
    print(f"Theoretical signed width   : {theoretical_bits} bits")

    for width in (32, 40, 48, 56, 64):
        fits = theoretical_max <= (2 ** (width - 1) - 1)
        print(f"  Fits INT{width:<2}: {'YES' if fits else 'NO'}")

    return {
        "layer": name,
        "observed_max_abs": int(observed_max),
        "observed_channel": int(observed_channel),
        "observed_bits": int(observed_bits),
        "theoretical_max_abs": theoretical_max,
        "theoretical_channel": int(bound_channel),
        "theoretical_bits": int(theoretical_bits),
    }


# ------------------------------------------------------------
# MAIN ANALYSIS
# ------------------------------------------------------------

def main():
    for path in (QUANT_PATH, METADATA_PATH, DATASET_PATH):
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    print("Loading quantized parameters...")
    qfile = np.load(QUANT_PATH)
    q = {key: qfile[key] for key in qfile.files}

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    q_min = int(metadata["q_min"])
    q_max = int(metadata["q_max"])
    act = metadata["activation_scales"]
    layers = metadata["layers"]

    print("Loading DS2 test dataset...")
    X = load_dataset(DATASET_PATH)

    print(f"Samples: {len(X)}")
    print(f"Input shape: {X.shape}")
    print(f"Batch size: {BATCH_SIZE}")

    # Theoretical input limits:
    # - Original network input is signed INT16.
    # - Activations after ReLU are in [0, q_max].
    input_limits = {
        "conv1": max(abs(q_min), abs(q_max)),
        "conv2": q_max,
        "fc1": q_max,
        "fc2": q_max,
    }

    layer_specs = [
        ("conv1", "conv1_weights", "conv1_biases"),
        ("conv2", "conv2_weights", "conv2_biases"),
        ("fc1", "fc1_weights", "fc1_biases"),
        ("fc2", "fc2_weights", "fc2_biases"),
    ]

    # Conservative theoretical bounds, calculated per output channel.
    bounds = {}
    for layer_name, weight_key, bias_key in layer_specs:
        bounds[layer_name] = theoretical_bound(
            q[weight_key],
            q[bias_key],
            input_limits[layer_name]
        )

    # Track observed maximum absolute accumulator per layer and channel.
    observed_per_channel = {
        name: np.zeros(q[weight_key].shape[0], dtype=np.int64)
        for name, weight_key, _ in layer_specs
    }

    print("\nRunning integer forward passes to measure observed accumulators...")

    for start in range(0, len(X), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(X))
        xb = X[start:end]

        # Input quantization
        x = quantize_tensor(xb, act["input"], q_min, q_max)

        # Conv1
        acc = integer_conv1d(
            x, q["conv1_weights"], q["conv1_biases"],
            stride=1, padding=3
        )
        observed_per_channel["conv1"] = np.maximum(
            observed_per_channel["conv1"],
            np.max(np.abs(acc), axis=(0, 2))
        )

        x = requantize_accumulator(
            acc,
            layers["conv1"]["input_scale"],
            layers["conv1"]["weight_scale"],
            layers["conv1"]["output_scale"],
            q_min, q_max
        )
        x = maxpool1d_int(np.maximum(x, 0))

        # Conv2
        acc = integer_conv1d(
            x, q["conv2_weights"], q["conv2_biases"],
            stride=1, padding=2
        )
        observed_per_channel["conv2"] = np.maximum(
            observed_per_channel["conv2"],
            np.max(np.abs(acc), axis=(0, 2))
        )

        x = requantize_accumulator(
            acc,
            layers["conv2"]["input_scale"],
            layers["conv2"]["weight_scale"],
            layers["conv2"]["output_scale"],
            q_min, q_max
        )
        x = maxpool1d_int(np.maximum(x, 0))

        # Flatten -> FC1
        x = x.reshape(x.shape[0], -1)
        acc = integer_linear(
            x, q["fc1_weights"], q["fc1_biases"]
        )
        observed_per_channel["fc1"] = np.maximum(
            observed_per_channel["fc1"],
            np.max(np.abs(acc), axis=0)
        )

        x = requantize_accumulator(
            acc,
            layers["fc1"]["input_scale"],
            layers["fc1"]["weight_scale"],
            layers["fc1"]["output_scale"],
            q_min, q_max
        )
        x = np.maximum(x, 0)

        # FC2
        acc = integer_linear(
            x, q["fc2_weights"], q["fc2_biases"]
        )
        observed_per_channel["fc2"] = np.maximum(
            observed_per_channel["fc2"],
            np.max(np.abs(acc), axis=0)
        )

        if start == 0 or end == len(X) or (start // BATCH_SIZE) % 20 == 0:
            print(f"Processed {end}/{len(X)} samples")

    print("\n" + "=" * 72)
    print("ACCUMULATOR WIDTH ANALYSIS")
    print("=" * 72)
    print("Observed values: measured on DS2 test data.")
    print("Theoretical values: conservative bound from full INT16 input range.")
    print("All measurements include the quantized bias.")

    results = []

    for layer_name, _, _ in layer_specs:
        per_channel = observed_per_channel[layer_name]
        observed_channel = int(np.argmax(per_channel))
        bound_channel = int(np.argmax(bounds[layer_name]))

        results.append(
            print_layer_result(
                layer_name,
                int(per_channel[observed_channel]),
                observed_channel,
                bounds[layer_name],
                bound_channel
            )
        )

    output_path = QUANT_DIR / "accumulator_analysis.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\n" + "=" * 72)
    print(f"Results saved to: {output_path}")
    print("Done.")


if __name__ == "__main__":
    main()
