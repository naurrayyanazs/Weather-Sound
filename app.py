import io
import json
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "weather_cnn.keras"
MEAN_PATH = APP_DIR / "models" / "weather_mean.npy"
STD_PATH = APP_DIR / "models" / "weather_std.npy"
CLASSES_PATH = APP_DIR / "models" / "classes.json"

SAMPLE_RATE = 22050
DURATION_SECONDS = 5
SEGMENT_LENGTH = SAMPLE_RATE * DURATION_SECONDS
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 64

st.set_page_config(
    page_title="Weather Sound Recognition",
    page_icon="🌦️",
    layout="wide"
)


# ---------------------------------------------------------
# Load trained artifacts
# ---------------------------------------------------------

@st.cache_resource
def load_artifacts():
    required_files = [
        MODEL_PATH,
        MEAN_PATH,
        STD_PATH,
        CLASSES_PATH
    ]

    missing = [
        str(path.relative_to(APP_DIR))
        for path in required_files
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "File model belum lengkap: " + ", ".join(missing)
        )

    # Load CNN model
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load normalization parameters
    mean = np.load(MEAN_PATH).astype(np.float32)
    std = np.load(STD_PATH).astype(np.float32)

    # Load class labels
    with open(CLASSES_PATH, "r", encoding="utf-8") as file:
        class_data = json.load(file)

    # Support JSON berbentuk list maupun dictionary
    if isinstance(class_data, dict):
        classes = class_data["classes"]
    else:
        classes = class_data

    if not isinstance(classes, list) or len(classes) != model.output_shape[-1]:
        raise ValueError("Jumlah kelas tidak sesuai dengan output model.")

    return model, mean, std, classes

# ---------------------------------------------------------
# Audio preprocessing - must match training pipeline
# ---------------------------------------------------------
def make_segments(audio: np.ndarray) -> list[np.ndarray]:
    """Split audio into non-overlapping 5-second segments.
    The final incomplete segment is zero-padded.
    """
    if len(audio) == 0:
        raise ValueError("Audio kosong atau tidak dapat dibaca.")

    if len(audio) <= SEGMENT_LENGTH:
        padded = np.pad(audio, (0, SEGMENT_LENGTH - len(audio)))
        return [padded.astype(np.float32)]

    segments = []
    for start in range(0, len(audio), SEGMENT_LENGTH):
        segment = audio[start:start + SEGMENT_LENGTH]

        if len(segment) < SEGMENT_LENGTH:
            segment = np.pad(
                segment,
                (0, SEGMENT_LENGTH - len(segment))
            )

        segments.append(segment.astype(np.float32))

    return segments


def audio_to_mel(segment: np.ndarray) -> np.ndarray:
    """Create one Mel spectrogram using the same parameters as training."""
    mel = librosa.feature.melspectrogram(
        y=segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db.astype(np.float32)


def predict_audio(audio_bytes: bytes, model, mean, std, classes):
    # Decode and resample external audio to mono, 22.05 kHz
    audio, sr = librosa.load(
        io.BytesIO(audio_bytes),
        sr=SAMPLE_RATE,
        mono=True
    )

    if audio.size == 0:
        raise ValueError("Audio tidak memiliki sampel yang dapat diproses.")

    segments = make_segments(audio)
    all_probabilities = []

    for segment in segments:
        mel = audio_to_mel(segment)

        # Add channel dimension and apply training normalization
        mel = mel[..., np.newaxis]
        mel = (mel - mean) / (std + 1e-8)
        model_input = np.expand_dims(mel, axis=0)

        probabilities = model.predict(model_input, verbose=0)[0]
        all_probabilities.append(probabilities)

    all_probabilities = np.asarray(all_probabilities)
    average_probabilities = all_probabilities.mean(axis=0)

    segment_predictions = []
    for index, probabilities in enumerate(all_probabilities, start=1):
        predicted_index = int(np.argmax(probabilities))
        segment_predictions.append({
            "Segmen": index,
            "Prediksi": classes[predicted_index],
            "Confidence": float(probabilities[predicted_index])
        })

    final_index = int(np.argmax(average_probabilities))

    return {
        "duration": len(audio) / SAMPLE_RATE,
        "sample_rate": SAMPLE_RATE,
        "segments": segment_predictions,
        "probabilities": average_probabilities,
        "prediction": classes[final_index],
        "confidence": float(average_probabilities[final_index]),
    }


# ---------------------------------------------------------
# User interface
# ---------------------------------------------------------
st.title("🌦️ Weather Sound Recognition")
st.caption(
    "Klasifikasi suara lingkungan menjadi Rain, Thunderstorm, atau Wind "
    "menggunakan CNN dan Mel Spectrogram."
)

with st.sidebar:
    st.header("Tentang Model")
    st.write("**Model:** 2D CNN")
    st.write("**Input:** Mel Spectrogram")
    st.write("**Sampling rate:** 22.050 Hz")
    st.write("**Durasi segmen:** 5 detik")
    st.write("**Kelas:** Rain, Thunderstorm, Wind")
    st.divider()
    confidence_threshold = st.slider(
        "Ambang confidence untuk peringatan",
        min_value=0.30,
        max_value=0.90,
        value=0.55,
        step=0.05
    )
    st.caption(
        "Ambang ini hanya memberi peringatan prediksi yang kurang meyakinkan; "
        "bukan detektor otomatis untuk suara di luar tiga kelas."
    )

try:
    model, mean, std, classes = load_artifacts()
except Exception as error:
    st.error(f"Model belum siap: {error}")
    st.info(
        "Pastikan folder models berisi weather_cnn.keras, "
        "normalization.npz, dan classes.json."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Unggah rekaman suara",
    type=["wav", "mp3", "flac", "ogg", "m4a"],
    help="Disarankan menggunakan WAV. Audio akan diubah menjadi mono 22.05 kHz."
)

if uploaded_file is not None:
    audio_bytes = uploaded_file.getvalue()

    st.subheader("Audio yang diunggah")
    st.audio(audio_bytes)

    if st.button("Identifikasi Suara", type="primary", use_container_width=True):
        with st.spinner("Memproses audio dan menjalankan prediksi CNN..."):
            try:
                result = predict_audio(
                    audio_bytes,
                    model,
                    mean,
                    std,
                    classes
                )

                st.success("Prediksi selesai.")

                st.subheader("Hasil identifikasi")
                col1, col2, col3 = st.columns(3)

                col1.metric("Prediksi dominan", result["prediction"].replace("_", " ").title())
                col2.metric("Confidence rata-rata", f'{result["confidence"]:.1%}')
                col3.metric("Durasi audio", f'{result["duration"]:.1f} detik')

                if result["confidence"] < confidence_threshold:
                    st.warning(
                        "Confidence prediksi berada di bawah ambang yang dipilih. "
                        "Periksa hasil dengan hati-hati; model tetap hanya memilih "
                        "di antara tiga kelas yang dipelajari."
                    )

                st.subheader("Probabilitas setiap kelas")
                probability_df = pd.DataFrame({
                    "Kelas": [name.title() for name in classes],
                    "Probabilitas": result["probabilities"]
                }).set_index("Kelas")

                st.bar_chart(probability_df)

                st.subheader("Prediksi per segmen audio")
                segment_df = pd.DataFrame(result["segments"])
                segment_df["Prediksi"] = segment_df["Prediksi"].str.title()
                segment_df["Confidence"] = segment_df["Confidence"].map(
                    lambda value: f"{value:.1%}"
                )
                st.dataframe(segment_df, use_container_width=True, hide_index=True)

                st.caption(
                    "Prediksi dominan dihitung dari rata-rata probabilitas seluruh "
                    "segmen. Confidence bukan probabilitas terkalibrasi dan hasil "
                    "tidak menjamin identifikasi cuaca yang sebenarnya."
                )

            except Exception as error:
                st.error(
                    "Audio gagal diproses. Coba gunakan file WAV/FLAC yang valid. "
                    f"Detail: {error}"
                )

st.divider()
st.caption(
    "Catatan: model dilatih hanya pada tiga kelas ESC-50 (Rain, Thunderstorm, Wind). "
    "Suara lain dapat tetap dipaksa masuk ke salah satu kelas tersebut."
)
