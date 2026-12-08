"""
Train the deployment CNN model from the original ESC-50 repository.

Expected data layout:
data/
  audio/
    *.wav
  meta/
    esc50.csv

This script trains a deployment model using the three target classes and
exports the artifacts required by app.py. Model evaluation should still be
reported separately using the predefined ESC-50 folds.
"""

import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

RANDOM_STATE = 42
SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 64
CLASSES = ["rain", "thunderstorm", "wind"]

BASE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BASE_DIR / "data" / "audio"
META_PATH = BASE_DIR / "data" / "meta" / "esc50.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


def extract_mel(file_path):
    audio, _ = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True,
        duration=5
    )

    expected_length = SAMPLE_RATE * 5
    if len(audio) < expected_length:
        audio = np.pad(audio, (0, expected_length - len(audio)))
    else:
        audio = audio[:expected_length]

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db.astype(np.float32)


def build_cnn(input_shape, number_of_classes):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.GlobalAveragePooling2D(),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(number_of_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def main():
    if not META_PATH.exists() or not AUDIO_DIR.exists():
        raise FileNotFoundError(
            "Dataset ESC-50 tidak ditemukan. Letakkan audio di data/audio "
            "dan metadata di data/meta/esc50.csv."
        )

    metadata = pd.read_csv(META_PATH)
    selected = metadata[metadata["category"].isin(CLASSES)].copy()
    selected = selected.sort_values(["category", "filename"]).reset_index(drop=True)

    counts = selected["category"].value_counts().to_dict()
    print("Distribusi kelas:", counts)

    if set(selected["category"]) != set(CLASSES):
        raise ValueError("Satu atau lebih kelas target tidak ditemukan.")
    if any(counts.get(name, 0) != 40 for name in CLASSES):
        print(
            "Peringatan: jumlah audio per kelas tidak sama dengan 40. "
            "Periksa versi dataset yang digunakan."
        )

    features = []
    labels = []

    for _, row in selected.iterrows():
        audio_path = AUDIO_DIR / row["filename"]
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio tidak ditemukan: {audio_path}")

        features.append(extract_mel(audio_path))
        labels.append(CLASSES.index(row["category"]))

    X = np.asarray(features, dtype=np.float32)[..., np.newaxis]
    y = np.asarray(labels, dtype=np.int64)

    # Shuffle before fitting. All selected labeled examples are used for
    # the deployment model; cross-validation evaluation remains separate.
    rng = np.random.default_rng(RANDOM_STATE)
    order = rng.permutation(len(X))
    X = X[order]
    y = y[order]

    mean = float(X.mean())
    std = float(X.std() + 1e-8)
    X = (X - mean) / std

    model = build_cnn(X.shape[1:], len(CLASSES))

    print("Training shape:", X.shape)
    print("Training deployment model on all selected ESC-50 samples...")

    model.fit(
        X,
        y,
        epochs=30,
        batch_size=8,
        shuffle=True,
        verbose=1
    )

    
    model.save(MODEL_DIR / "weather_cnn.keras")

    # Save normalization parameters
    np.save(
        MODEL_DIR / "weather_mean.npy",
        np.array(mean, dtype=np.float32)
    )
    np.save(
        MODEL_DIR / "weather_std.npy",
        np.array(std, dtype=np.float32)
    )

    # Save class labels
    with open(MODEL_DIR / "classes.json", "w", encoding="utf-8") as file:
        json.dump({"classes": CLASSES}, file, indent=2)

    print("\nArtifacts berhasil disimpan di folder models/")
    print("- models/weather_cnn.keras")
    print("- models/weather_mean.npy")
    print("- models/weather_std.npy")
    print("- models/classes.json")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
