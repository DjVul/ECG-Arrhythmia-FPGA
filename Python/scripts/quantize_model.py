
import os
import json
import numpy as np
import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

BIT_WIDTH = 16       # Choose 8 or 16

NUM_CLASSES = 5
CLASS_NAMES = ["N", "S", "V", "F", "Q"]

CALIBRATION_BATCH_SIZE = 256


# ============================================================
# PATHS
# ============================================================

script_dir = os.path.dirname(os.path.abspath(__file__))

data_dir = os.path.abspath(
    os.path.join(script_dir, "..", "data", "MIT-BIH")
)

models_dir = os.path.abspath(
    os.path.join(script_dir, "..", "models")
)

model_path = os.path.join(
    models_dir,
    "ecg_cnn_best.pth"
)

output_dir = os.path.join(
    models_dir,
    f"quantized_int{BIT_WIDTH}"
)

os.makedirs(output_dir, exist_ok=True)


# ============================================================
# QUANTIZATION PARAMETERS
# ============================================================

if BIT_WIDTH not in [8, 16]:
    raise ValueError("BIT_WIDTH must be 8 or 16")

Q_MAX = 2 ** (BIT_WIDTH - 1) - 1
Q_MIN = -2 ** (BIT_WIDTH - 1)

QUANT_DTYPE = np.int8 if BIT_WIDTH == 8 else np.int16

BIAS_DTYPE = np.int32


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cpu")


# ============================================================
# CNN MODEL
# ============================================================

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


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

model = ECG_CNN(NUM_CLASSES).to(device)

checkpoint = torch.load(
    model_path,
    map_location=device,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Trained model loaded")
print("Best epoch:", checkpoint["epoch"])


# ============================================================
# LOAD CALIBRATION DATA
# ============================================================

train_data = np.load(
    os.path.join(data_dir, "DS1_train.npz")
)

X_calibration = train_data["X"]

print("\nCalibration dataset loaded")
print("Samples:", len(X_calibration))
print("Input shape:", X_calibration.shape)


# ============================================================
# ACTIVATION CALIBRATION
# ============================================================

activation_max = {}


def create_hook(name):

    def hook(module, inputs, output):

        max_value = torch.max(
            torch.abs(output)
        ).item()

        if name not in activation_max:

            activation_max[name] = max_value

        else:

            activation_max[name] = max(
                activation_max[name],
                max_value
            )

    return hook


# Measure activations after each ReLU / final layer

calibration_layers = {
    "pool1": model.pool1,
    "pool2": model.pool2,
    "relu3": model.relu3,
    "fc2": model.fc2
}

for name, layer in calibration_layers.items():

    layer.register_forward_hook(
        create_hook(name)
    )


# Measure input range

input_max = np.max(
    np.abs(X_calibration)
).item()

print("\nInput maximum:", input_max)


# Run calibration

print("\nCalibrating activations...")

with torch.no_grad():

    for start in range(
        0,
        len(X_calibration),
        CALIBRATION_BATCH_SIZE
    ):

        batch = X_calibration[
            start:start + CALIBRATION_BATCH_SIZE
        ]

        inputs = torch.tensor(
            batch,
            dtype=torch.float32
        )

        model(inputs)


# ============================================================
# ACTIVATION SCALE FACTORS
# ============================================================

activation_max["input"] = float(input_max)

activation_scales = {}

for name, max_value in activation_max.items():

    scale = max_value / Q_MAX

    if scale == 0:
        scale = 1.0

    activation_scales[name] = scale


print("\nActivation calibration results:")

for name, max_value in activation_max.items():

    print(
        f"{name:10s} "
        f"Max: {max_value:.8f} "
        f"Scale: {activation_scales[name]:.10e}"
    )


# ============================================================
# WEIGHT AND BIAS QUANTIZATION
# ============================================================

layers = {

    "conv1": {
        "module": model.conv1,
        "input_scale": activation_scales["input"],
        "output_scale": activation_scales["pool1"]
    },

    "conv2": {
        "module": model.conv2,
        "input_scale": activation_scales["pool1"],
        "output_scale": activation_scales["pool2"]
    },

    "fc1": {
        "module": model.fc1,
        "input_scale": activation_scales["pool2"],
        "output_scale": activation_scales["relu3"]
    },

    "fc2": {
        "module": model.fc2,
        "input_scale": activation_scales["relu3"],
        "output_scale": activation_scales["fc2"]
    }

}


quantized_parameters = {}
quantization_metadata = {}


print("\nQuantizing weights and biases...\n")


for name, layer_info in layers.items():

    layer = layer_info["module"]

    weights = layer.weight.detach().cpu().numpy()
    biases = layer.bias.detach().cpu().numpy()

    # --------------------------------------------------------
    # PER-CHANNEL WEIGHT SCALE
    # --------------------------------------------------------

    weight_max = np.max(
        np.abs(weights),
        axis=tuple(range(1, weights.ndim))
    )

    weight_scale = weight_max / Q_MAX

    weight_scale[weight_scale == 0] = 1.0

    # --------------------------------------------------------
    # QUANTIZE WEIGHTS
    # --------------------------------------------------------

    scale_shape = (
        weight_scale.shape[0],
    ) + (1,) * (weights.ndim - 1)

    quantized_weights = np.round(
        weights / weight_scale.reshape(scale_shape)
    )

    quantized_weights = np.clip(
        quantized_weights,
        Q_MIN,
        Q_MAX
    ).astype(QUANT_DTYPE)

    # --------------------------------------------------------
    # BIAS SCALE
    # --------------------------------------------------------

    input_scale = layer_info["input_scale"]

    bias_scale = input_scale * weight_scale

    # --------------------------------------------------------
    # QUANTIZE BIAS
    # --------------------------------------------------------

    quantized_biases = np.round(
        biases / bias_scale
    )

    int32_limits = np.iinfo(np.int32)

    if np.any(quantized_biases < int32_limits.min) or \
       np.any(quantized_biases > int32_limits.max):

        raise OverflowError(
            f"{name}: bias exceeds INT32 range"
        )

    quantized_biases = quantized_biases.astype(
        BIAS_DTYPE
    )

    # --------------------------------------------------------
    # STORE PARAMETERS
    # --------------------------------------------------------

    quantized_parameters[f"{name}_weights"] = (
        quantized_weights
    )

    quantized_parameters[f"{name}_biases"] = (
        quantized_biases
    )

    # --------------------------------------------------------
    # STORE METADATA
    # --------------------------------------------------------

    quantization_metadata[name] = {

        "weight_shape": list(weights.shape),

        "bias_shape": list(biases.shape),

        "weight_scale": weight_scale.tolist(),

        "input_scale": float(input_scale),

        "output_scale": float(layer_info["output_scale"]),

        "bias_scale": bias_scale.tolist()

    }

    print(name)

    print("  Weight scale:", weight_scale)

    print("  Input scale:", input_scale)

    print("  Output scale:", layer_info["output_scale"])

    print("  Bias scale:", bias_scale)


# ============================================================
# SAVE QUANTIZED PARAMETERS
# ============================================================

npz_path = os.path.join(
    output_dir,
    f"ecg_cnn_int{BIT_WIDTH}.npz"
)

np.savez_compressed(
    npz_path,
    **quantized_parameters
)


# ============================================================
# SAVE QUANTIZATION METADATA
# ============================================================

metadata = {

    "bit_width": BIT_WIDTH,

    "quantization_type": "symmetric_per_channel_weights",

    "weight_dtype": f"int{BIT_WIDTH}",

    "bias_dtype": "int32",

    "activation_dtype": f"int{BIT_WIDTH}",

    "q_min": Q_MIN,

    "q_max": Q_MAX,

    "class_names": CLASS_NAMES,

    "activation_max": {
        name: float(value)
        for name, value in activation_max.items()
    },

    "activation_scales": {
        name: float(value)
        for name, value in activation_scales.items()
    },

    "layers": quantization_metadata

}


json_path = os.path.join(
    output_dir,
    "quantization_metadata.json"
)

with open(json_path, "w") as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ============================================================
# SUMMARY
# ============================================================

print("\n===================================")
print("QUANTIZATION FINISHED")
print("===================================")

print("Bit width:", BIT_WIDTH)

print("\nQuantized parameters:")
print(npz_path)

print("\nQuantization metadata:")
print(json_path)

print("\nAll weights and biases quantized successfully!")
