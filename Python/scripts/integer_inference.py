"""
Integer-only inference for the quantized ECG CNN.

Expected files:
  Python/models/ecg_cnn_best.pth
  Python/models/quantized_int16/ecg_cnn_int16.npz
  Python/models/quantized_int16/quantization_metadata.json
  Python/data/MIT-BIH/DS2_test.npz

Run from Spyder or:
  python integer_inference.py

The implementation uses INT16 inputs/weights, INT32 stored biases,
and INT64 accumulators to avoid overflow during the software reference test.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ------------------------------------------------------------
# PATHS AND SETTINGS
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_DIR = SCRIPT_DIR.parent

MODEL_PATH = PYTHON_DIR / "models" / "ecg_cnn_best.pth"
QUANT_DIR = PYTHON_DIR / "models" / "quantized_int16"
QUANT_PATH = QUANT_DIR / "ecg_cnn_int16.npz"
METADATA_PATH = QUANT_DIR / "quantization_metadata.json"
DATASET_PATH = PYTHON_DIR / "data" / "MIT-BIH" / "DS2_test.npz"

BATCH_SIZE = 128


# ------------------------------------------------------------
# ORIGINAL FP32 MODEL
# ------------------------------------------------------------

class ECG_CNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=7, padding=3)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, padding=2)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 64, 64)
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def load_fp32_model(path):
    model = ECG_CNN()

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()
    return model


# ------------------------------------------------------------
# DATASET LOADING
# ------------------------------------------------------------

def load_dataset(path):
    data = np.load(path)

    # Expected names from the dataset preparation script.
    # The fallback makes the script tolerant of common alternatives.
    x_key = "X" if "X" in data.files else None
    y_key = "y" if "y" in data.files else None

    if x_key is None:
        candidates = [k for k in data.files if k.lower() in ("x_test", "x_data", "signals")]
        if len(candidates) == 1:
            x_key = candidates[0]

    if y_key is None:
        candidates = [k for k in data.files if k.lower() in ("y_test", "y_data", "labels")]
        if len(candidates) == 1:
            y_key = candidates[0]

    if x_key is None or y_key is None:
        raise KeyError(
            f"Could not identify X/y arrays in {path}. "
            f"Available arrays: {data.files}"
        )

    X = data[x_key].astype(np.float32)
    y = data[y_key].astype(np.int64)

    if X.ndim == 2:
        X = X[:, np.newaxis, :]

    return X, y


# ------------------------------------------------------------
# INTEGER QUANTIZATION HELPERS
# ------------------------------------------------------------

def quantize_tensor(x, scale, q_min, q_max):
    q = np.rint(x / scale)
    return np.clip(q, q_min, q_max).astype(np.int16)


def requantize_accumulator(acc, input_scale, weight_scales,
                           output_scale, q_min, q_max):
    """
    acc already includes INT32 bias.
    Each output channel has its own weight scale.
    """
    multiplier = (
        input_scale * np.asarray(weight_scales, dtype=np.float64)
        / output_scale
    )

    # Broadcast per-output-channel multiplier over all remaining dimensions.
    shape = (1, len(multiplier)) + (1,) * (acc.ndim - 2)
    multiplier = multiplier.reshape(shape)

    output = np.rint(acc.astype(np.float64) * multiplier)
    return np.clip(output, q_min, q_max).astype(np.int16)


# ------------------------------------------------------------
# INTEGER CONVOLUTION / FULLY CONNECTED LAYERS
# ------------------------------------------------------------

def integer_conv1d(x, weights, bias, stride, padding):
    """
    x:       [N, Cin, L] INT16
    weights: [Cout, Cin, K] INT16
    bias:    [Cout] INT32
    returns: INT64 accumulator [N, Cout, Lout]
    """
    if padding:
        x = np.pad(x, ((0, 0), (0, 0), (padding, padding)),
                   mode="constant")

    kernel_size = weights.shape[2]
    windows = np.lib.stride_tricks.sliding_window_view(
        x, kernel_size, axis=2
    )[:, :, ::stride, :]

    # Explicit INT64 accumulation prevents intermediate overflow.
    acc = np.einsum(
        "nclk,ock->nol",
        windows.astype(np.int64),
        weights.astype(np.int64),
        optimize=True
    )

    acc += bias.astype(np.int64)[np.newaxis, :, np.newaxis]
    return acc


def integer_linear(x, weights, bias):
    """
    x:       [N, In] INT16
    weights: [Out, In] INT16
    bias:    [Out] INT32
    returns: INT64 accumulator [N, Out]
    """
    acc = x.astype(np.int64) @ weights.astype(np.int64).T
    acc += bias.astype(np.int64)[np.newaxis, :]
    return acc


def maxpool1d_int(x):
    # Kernel=2, stride=2. MaxPool works directly on quantized values
    # because all values share the same positive activation scale.
    n, c, length = x.shape
    x = x[:, :, :length - (length % 2)]
    return x.reshape(n, c, -1, 2).max(axis=3)


# ------------------------------------------------------------
# COMPLETE INTEGER-ONLY FORWARD PASS
# ------------------------------------------------------------

def integer_forward(X, qparams, metadata):
    q_min = metadata["q_min"]
    q_max = metadata["q_max"]
    act = metadata["activation_scales"]
    layers = metadata["layers"]

    # Input is represented using the calibrated input scale.
    x = quantize_tensor(X, act["input"], q_min, q_max)

    # Conv1 -> ReLU -> MaxPool1
    acc = integer_conv1d(
        x,
        qparams["conv1_weights"],
        qparams["conv1_biases"],
        stride=1,
        padding=3
    )
    x = requantize_accumulator(
        acc,
        layers["conv1"]["input_scale"],
        layers["conv1"]["weight_scale"],
        layers["conv1"]["output_scale"],
        q_min,
        q_max
    )
    x = np.maximum(x, 0)
    x = maxpool1d_int(x)

    # Conv2 -> ReLU -> MaxPool2
    acc = integer_conv1d(
        x,
        qparams["conv2_weights"],
        qparams["conv2_biases"],
        stride=1,
        padding=2
    )
    x = requantize_accumulator(
        acc,
        layers["conv2"]["input_scale"],
        layers["conv2"]["weight_scale"],
        layers["conv2"]["output_scale"],
        q_min,
        q_max
    )
    x = np.maximum(x, 0)
    x = maxpool1d_int(x)

    # Flatten -> FC1 -> ReLU
    x = x.reshape(x.shape[0], -1)
    acc = integer_linear(
        x,
        qparams["fc1_weights"],
        qparams["fc1_biases"]
    )
    x = requantize_accumulator(
        acc,
        layers["fc1"]["input_scale"],
        layers["fc1"]["weight_scale"],
        layers["fc1"]["output_scale"],
        q_min,
        q_max
    )
    x = np.maximum(x, 0)

    # Dropout is disabled during inference (model.eval()).
    # FC2 -> logits
    acc = integer_linear(
        x,
        qparams["fc2_weights"],
        qparams["fc2_biases"]
    )
    logits_q = requantize_accumulator(
        acc,
        layers["fc2"]["input_scale"],
        layers["fc2"]["weight_scale"],
        layers["fc2"]["output_scale"],
        q_min,
        q_max
    )

    return logits_q


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():
    for path in (MODEL_PATH, QUANT_PATH, METADATA_PATH, DATASET_PATH):
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    print("Loading quantized parameters...")
    qparams_file = np.load(QUANT_PATH)
    qparams = {key: qparams_file[key] for key in qparams_file.files}

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print("Loading test dataset...")
    X, y_true = load_dataset(DATASET_PATH)

    print("Loading original FP32 model...")
    model = load_fp32_model(MODEL_PATH)

    fp32_predictions = []
    int_predictions = []

    print("\nRunning inference...")
    for start in range(0, len(X), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(X))
        xb = X[start:end]

        with torch.no_grad():
            logits = model(torch.from_numpy(xb))
            pred_fp32 = logits.argmax(dim=1).cpu().numpy()

        logits_int = integer_forward(xb, qparams, metadata)
        pred_int = logits_int.argmax(axis=1)

        fp32_predictions.extend(pred_fp32.tolist())
        int_predictions.extend(pred_int.tolist())

        if (start // BATCH_SIZE) % 10 == 0:
            print(f"Processed {end}/{len(X)} samples")

    fp32_predictions = np.asarray(fp32_predictions)
    int_predictions = np.asarray(int_predictions)

    fp32_accuracy = accuracy_score(y_true, fp32_predictions)
    int_accuracy = accuracy_score(y_true, int_predictions)
    agreement = np.mean(fp32_predictions == int_predictions)

    class_names = metadata.get("class_names", ["N", "S", "V", "F", "Q"])

    print("\n========================================")
    print("INFERENCE COMPARISON")
    print("========================================")
    print(f"FP32 accuracy:       {fp32_accuracy * 100:.2f}%")
    print(f"INT16 accuracy:      {int_accuracy * 100:.2f}%")
    print(f"Prediction agreement:{agreement * 100: .2f}%")

    print("\nFP32 confusion matrix:")
    print(confusion_matrix(y_true, fp32_predictions))

    print("\nINT16 confusion matrix:")
    print(confusion_matrix(y_true, int_predictions))

    print("\nINT16 classification report:")
    print(classification_report(
        y_true,
        int_predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    ))

    print("\nDone.")


if __name__ == "__main__":
    main()
