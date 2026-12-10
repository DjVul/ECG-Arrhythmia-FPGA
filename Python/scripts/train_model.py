
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import WeightedRandomSampler
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001

NUM_CLASSES = 5

CLASS_NAMES = ["N", "S", "V", "F", "Q"]


# ============================================================
# LOAD DATASET
# ============================================================

script_dir = os.path.dirname(os.path.abspath(__file__))

data_dir = os.path.abspath(
    os.path.join(script_dir, "..", "data", "MIT-BIH")
)

models_dir = os.path.abspath(
    os.path.join(script_dir, "..", "models")
)

os.makedirs(models_dir, exist_ok=True)

train_data = np.load(os.path.join(data_dir, "DS1_train.npz"))
test_data = np.load(os.path.join(data_dir, "DS2_test.npz"))

X_train = train_data["X"]
y_train = train_data["y"]

X_val = test_data["X"]
y_val = test_data["y"]

print("Dataset loaded")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Input shape:", X_train.shape)


# ============================================================
# PYTORCH DATASET
# ============================================================

class ECGDataset(Dataset):

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


train_dataset = ECGDataset(X_train, y_train)

class_counts = np.bincount(y_train)

class_weights = 1.0 / class_counts

sample_weights = class_weights[y_train]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

val_dataset = ECGDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nDevice:", device)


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


model = ECG_CNN(NUM_CLASSES).to(device)

print("\nModel parameters:",
      sum(p.numel() for p in model.parameters()))


# ============================================================
# LOSS AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# TRAINING
# ============================================================

def train_one_epoch():

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# ============================================================
# VALIDATION
# ============================================================

def validate():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=range(NUM_CLASSES)
    )

    return epoch_loss, epoch_accuracy, matrix


# ============================================================
# TRAINING LOOP
# ============================================================

best_val_loss = float("inf")

model_path = os.path.join(
    models_dir,
    "ecg_cnn_best.pth"
)

print("\nStarting training...\n")

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy, matrix = validate()

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy:.2f}%"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "class_names": CLASS_NAMES
            },
            model_path
        )


# ============================================================
# BEST MODEL EVALUATION
# ============================================================

checkpoint = torch.load(
    model_path,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])

val_loss, val_accuracy, matrix = validate()

print("\nTraining finished!")

print("Best epoch:", checkpoint["epoch"])
print("Best validation loss:", best_val_loss)
print(f"Validation accuracy: {val_accuracy:.2f}%")

print("\nConfusion Matrix:")
print(matrix)

print("\nClass Recall:")

for i, class_name in enumerate(CLASS_NAMES):

    class_total = matrix[i].sum()

    if class_total > 0:
        recall = matrix[i, i] / class_total * 100
    else:
        recall = 0.0

    print(f"{class_name}: {recall:.2f}%")


print("\nModel saved to:")
print(model_path)
