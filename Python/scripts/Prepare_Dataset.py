import time
import wfdb
import numpy as np
import os
from collections import Counter


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

script_dir = os.path.dirname(os.path.abspath(__file__))

data_dir = os.path.abspath(
    os.path.join(script_dir, "..", "data", "MIT-BIH")
)

os.makedirs(data_dir, exist_ok=True)


# --------------------------------------------------
# 2. Define training and testing records
# --------------------------------------------------

DS1_RECORDS = [
    "101", "106", "108", "109", "112", "114",
    "115", "116", "118", "119", "122", "124",
    "201", "203", "205", "207", "208", "209",
    "215", "220", "223", "230", "202"
]

DS2_RECORDS = [
    "100", "103", "105", "111", "113", "117",
    "121", "123", "200", "210", "212", "213",
    "214", "219", "221", "222", "228", "231",
    "232", "233", "234"
]


# --------------------------------------------------
# 3. AAMI class mapping
# --------------------------------------------------

class_mapping = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    "A": 1, "a": 1, "J": 1, "S": 1,
    "V": 2, "E": 2,
    "F": 3,
    "/": 4, "f": 4, "Q": 4
}

class_names = ["N", "S", "V", "F", "Q"]


# --------------------------------------------------
# 4. Function for loading and processing records
# --------------------------------------------------

def load_record_with_retry(record_id, max_attempts=10):

    for attempt in range(1, max_attempts + 1):

        try:
            print(
                f"Loading record {record_id}, "
                f"attempt {attempt}/{max_attempts}"
            )

            record = wfdb.rdrecord(
                record_id,
                pn_dir="mitdb"
            )

            annotation = wfdb.rdann(
                record_id,
                "atr",
                pn_dir="mitdb"
            )

            return record, annotation

        except Exception as error:

            print("Download error:", error)

            if attempt == max_attempts:
                raise

            print("Retrying in 5 seconds...")
            time.sleep(5)

def prepare_records(record_list):

    X = []
    y = []
    record_ids = []

    window_size = 256
    half_window = window_size // 2

    for record_id in record_list:

        record, annotation = load_record_with_retry(record_id)        

        print("\nProcessing record:", record_id)

        # Find MLII channel
        if "MLII" not in record.sig_name:
            print("MLII channel not found. Skipping.")
            continue

        channel_index = record.sig_name.index("MLII")

        ecg = record.p_signal[:, channel_index]


        # Extract individual beats
        for sample, symbol in zip(
            annotation.sample,
            annotation.symbol
        ):

            if symbol not in class_mapping:
                continue

            start = sample - half_window
            end = sample + half_window

            if start < 0 or end > len(ecg):
                continue

            segment = ecg[start:end].copy()

            # Mean centering
            segment = segment - np.mean(segment)

            # Normalize to [-1, 1]
            segment = segment / (
                np.max(np.abs(segment)) + 1e-8
            )

            X.append(segment)
            y.append(class_mapping[symbol])
            record_ids.append(record_id)

    # Convert to NumPy arrays
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    record_ids = np.asarray(record_ids, dtype="U3")

    # Add channel dimension for Conv1d
    X = X[:, np.newaxis, :]

    return X, y, record_ids


# --------------------------------------------------
# 5. Prepare DS1 and DS2
# --------------------------------------------------

print("\n========== PREPARING DS1 ==========")

X_train, y_train, train_record_ids = prepare_records(
    DS1_RECORDS
)

print("\n========== PREPARING DS2 ==========")

X_test, y_test, test_record_ids = prepare_records(
    DS2_RECORDS
)


# --------------------------------------------------
# 6. Display dataset information
# --------------------------------------------------

def show_statistics(name, X, y):

    print("\n", name)
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    counts = Counter(y)

    print("\nClass distribution:")

    for class_id, count in sorted(counts.items()):
        print(class_names[class_id], ":", count)


show_statistics("TRAINING DATASET", X_train, y_train)

show_statistics("TEST DATASET", X_test, y_test)


# --------------------------------------------------
# 7. Save datasets
# --------------------------------------------------

np.savez_compressed(
    os.path.join(data_dir, "DS1_train.npz"),
    X=X_train,
    y=y_train,
    record_ids=train_record_ids
)

np.savez_compressed(
    os.path.join(data_dir, "DS2_test.npz"),
    X=X_test,
    y=y_test,
    record_ids=test_record_ids
)

print("\nDatasets successfully saved!")
