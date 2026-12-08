import io
import json
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# ---------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "weather_cnn.keras"
MEAN_PATH = APP_DIR / "models" / "weather_mean.npy"
STD_PATH = APP_DIR / "models" / "weather_std.npy"
CLASSES_PATH = APP_DIR / "models" / "classes.json"

SAMPLE_RATE = 22050
DURATION_SECONDS = 5
SEGMENT_LENGTH = SAMPLE_RATE * DURATION_SECONDS
MIN_LAST_SEGMENT = SAMPLE_RATE  # segmen terakhir < 1 detik diabaikan
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 64

# Metadata tampilan per kelas
CLASS_META = {
    "rain": {
        "label": "Hujan",
        "emoji": "🌧️",
        "color": "#38bdf8",
        "desc": "Energi tersebar merata pada rentang frekuensi luas dengan pola "
                "yang relatif stabil sepanjang waktu.",
    },
    "thunderstorm": {
        "label": "Badai Petir",
        "emoji": "⛈️",
        "color": "#a78bfa",
        "desc": "Lonjakan amplitudo tajam dengan energi dominan pada frekuensi "
                "rendah, terutama saat dentuman petir.",
    },
    "wind": {
        "label": "Angin",
        "emoji": "💨",
        "color": "#34d399",
        "desc": "Energi terkonsentrasi di frekuensi rendah dengan fluktuasi "
                "intensitas yang halus dan berkelanjutan.",
    },
}
DEFAULT_META = {"label": "Lainnya", "emoji": "🔊", "color": "#94a3b8", "desc": ""}

# Hasil evaluasi 5-fold cross-validation dari notebook
MODEL_COMPARISON = pd.DataFrame(
    {
        "Model": ["Random Forest", "SVM", "CNN (dipakai di app)"],
        "Accuracy": [0.9250, 0.8833, 0.8083],
        "F1-Score": [0.9248, 0.8850, 0.7972],
    }
)
CNN_REPORT = pd.DataFrame(
    {
        "Kelas": ["Rain", "Thunderstorm", "Wind"],
        "Precision": [0.84, 0.78, 0.81],
        "Recall": [0.93, 0.95, 0.55],
        "F1-Score": [0.88, 0.85, 0.66],
        "Support": [40, 40, 40],
    }
)
CNN_CM = np.array([[37, 0, 3], [0, 38, 2], [7, 11, 22]])

st.set_page_config(
    page_title="Weather Sound Recognition",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1200px; }

.hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #4c1d95 100%);
    border-radius: 24px; padding: 2.4rem 2.6rem; color: #fff;
    position: relative; overflow: hidden;
    box-shadow: 0 20px 45px rgba(30, 58, 138, 0.35);
    margin-bottom: 1.5rem;
}
.hero::after {
    content: "🌦️"; position: absolute; right: 2.2rem; top: 0.6rem;
    font-size: 8rem; opacity: 0.16;
}
.hero h1 { font-size: 2.3rem; font-weight: 800; margin: 0 0 .4rem 0; letter-spacing: -0.5px; }
.hero p { font-size: 1.02rem; opacity: .85; margin: 0; max-width: 680px; line-height: 1.55; }
.chips { margin-top: 1.1rem; display: flex; gap: .5rem; flex-wrap: wrap; }
.chip {
    background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
    padding: .3rem .85rem; border-radius: 999px; font-size: .8rem; font-weight: 600;
    backdrop-filter: blur(6px);
}

.card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(148,163,184,.25);
    border-radius: 18px; padding: 1.2rem 1.4rem; height: 100%;
}
.card h4 { margin: 0 0 .35rem 0; font-size: 1.02rem; }
.card p { margin: 0; opacity: .75; font-size: .9rem; line-height: 1.5; }

.result-card {
    border-radius: 22px; padding: 1.8rem 2rem; color: #fff;
    box-shadow: 0 14px 32px rgba(0,0,0,.25);
}
.result-card .emoji { font-size: 4rem; line-height: 1; }
.result-card .kicker { text-transform: uppercase; letter-spacing: 1.5px; font-size: .75rem; opacity: .85; font-weight: 700; }
.result-card .title { font-size: 2.2rem; font-weight: 800; margin: .1rem 0 .3rem 0; }
.result-card .desc { opacity: .92; font-size: .95rem; line-height: 1.5; }

.kpi {
    background: var(--secondary-background-color);
    border: 1px solid rgba(148,163,184,.25);
    border-radius: 16px; padding: 1rem 1.2rem; text-align: left;
}
.kpi .v { font-size: 1.7rem; font-weight: 800; }
.kpi .l { font-size: .78rem; opacity: .65; text-transform: uppercase; letter-spacing: 1px; font-weight: 600; }

.pbar-row { margin: .75rem 0; }
.pbar-head { display: flex; justify-content: space-between; font-weight: 600; font-size: .95rem; margin-bottom: .3rem; }
.pbar-track { width: 100%; height: 14px; background: rgba(148,163,184,.25); border-radius: 999px; overflow: hidden; }
.pbar-fill { height: 100%; border-radius: 999px; }

.step { display:flex; gap:.8rem; align-items:flex-start; margin:.6rem 0; }
.step .n {
    background: linear-gradient(135deg,#3b82f6,#8b5cf6); color:#fff; font-weight:700;
    min-width: 28px; height: 28px; border-radius: 50%; display:flex; align-items:center; justify-content:center; font-size:.85rem;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #3b82f6, #8b5cf6); border: none; color: #fff;
    border-radius: 14px; padding: .75rem 1rem; font-weight: 700; font-size: 1rem;
    box-shadow: 0 8px 20px rgba(99,102,241,.35); transition: transform .15s;
}
div.stButton > button[kind="primary"]:hover { transform: translateY(-2px); }
.stTabs [data-baseweb="tab-list"] { gap: .4rem; }
.stTabs [data-baseweb="tab"] { border-radius: 12px 12px 0 0; padding: .6rem 1.1rem; font-weight: 600; }
footer {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Helper
# ---------------------------------------------------------
def meta_of(name: str) -> dict:
    return CLASS_META.get(name.lower(), DEFAULT_META | {"label": name.title()})


@st.cache_resource(show_spinner="Memuat model CNN...")
def load_artifacts():
    required_files = [MODEL_PATH, MEAN_PATH, STD_PATH, CLASSES_PATH]
    missing = [
        str(p.relative_to(APP_DIR)) for p in required_files if not p.exists()
    ]
    if missing:
        raise FileNotFoundError("File model belum lengkap: " + ", ".join(missing))

    model = tf.keras.models.load_model(MODEL_PATH)
    mean = np.load(MEAN_PATH).astype(np.float32)
    std = np.load(STD_PATH).astype(np.float32)

    with open(CLASSES_PATH, "r", encoding="utf-8") as file:
        class_data = json.load(file)
    classes = class_data["classes"] if isinstance(class_data, dict) else class_data

    if not isinstance(classes, list) or len(classes) != model.output_shape[-1]:
        raise ValueError("Jumlah kelas tidak sesuai dengan output model.")
    return model, mean, std, classes


def make_segments(audio: np.ndarray) -> list:
    """Potong audio menjadi segmen 5 detik; segmen terakhir di-zero-pad."""
    if len(audio) == 0:
        raise ValueError("Audio kosong atau tidak dapat dibaca.")
    if len(audio) <= SEGMENT_LENGTH:
        return [np.pad(audio, (0, SEGMENT_LENGTH - len(audio))).astype(np.float32)]

    segments = []
    for start in range(0, len(audio), SEGMENT_LENGTH):
        seg = audio[start : start + SEGMENT_LENGTH]
        if len(seg) < MIN_LAST_SEGMENT and segments:
            continue
        if len(seg) < SEGMENT_LENGTH:
            seg = np.pad(seg, (0, SEGMENT_LENGTH - len(seg)))
        segments.append(seg.astype(np.float32))
    return segments


def audio_to_mel(segment: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=segment, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def predict_audio(audio_bytes: bytes, model, mean, std, classes) -> dict:
    audio, _ = librosa.load(io.BytesIO(audio_bytes), sr=SAMPLE_RATE, mono=True)
    if audio.size == 0:
        raise ValueError("Audio tidak memiliki sampel yang dapat diproses.")

    segments = make_segments(audio)
    batch = np.stack([audio_to_mel(s) for s in segments])[..., np.newaxis]
    batch = (batch - mean) / (std + 1e-8)

    all_probs = model.predict(batch, verbose=0)
    avg_probs = all_probs.mean(axis=0)
    final_idx = int(np.argmax(avg_probs))

    rows = []
    for i, probs in enumerate(all_probs):
        idx = int(np.argmax(probs))
        rows.append(
            {
                "Segmen": i + 1,
                "Rentang (detik)": f"{i * DURATION_SECONDS}–{(i + 1) * DURATION_SECONDS}",
                "Prediksi": classes[idx],
                "Confidence": float(probs[idx]),
            }
        )

    return {
        "audio": audio,
        "duration": len(audio) / SAMPLE_RATE,
        "segments": rows,
        "segment_probs": all_probs,
        "probabilities": avg_probs,
        "prediction": classes[final_idx],
        "confidence": float(avg_probs[final_idx]),
        "classes": classes,
    }


def plot_style(fig, ax_list):
    fig.patch.set_alpha(0)
    for ax in ax_list:
        ax.set_facecolor("none")
        for spine in ax.spines.values():
            spine.set_color("#94a3b8")
        ax.tick_params(colors="#94a3b8")
        ax.xaxis.label.set_color("#94a3b8")
        ax.yaxis.label.set_color("#94a3b8")
        ax.title.set_color("#94a3b8")


def fig_waveform(audio, color):
    fig, ax = plt.subplots(figsize=(10, 2.6))
    librosa.display.waveshow(audio, sr=SAMPLE_RATE, ax=ax, color=color)
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Amplitudo")
    plot_style(fig, [ax])
    fig.tight_layout()
    return fig


def fig_mel(audio):
    mel_db = librosa.power_to_db(
        librosa.feature.melspectrogram(
            y=audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        ),
        ref=np.max,
    )
    fig, ax = plt.subplots(figsize=(10, 3.4))
    img = librosa.display.specshow(
        mel_db, sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
        x_axis="time", y_axis="mel", ax=ax, cmap="magma",
    )
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.tick_params(colors="#94a3b8")
    ax.set_xlabel("Waktu (detik)")
    plot_style(fig, [ax])
    fig.tight_layout()
    return fig


def fig_timeline(seg_probs, classes):
    fig, ax = plt.subplots(figsize=(10, 3))
    x = np.arange(1, len(seg_probs) + 1)
    for i, name in enumerate(classes):
        ax.plot(x, seg_probs[:, i], marker="o", linewidth=2.4,
                color=meta_of(name)["color"], label=meta_of(name)["label"])
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xlabel("Segmen (5 detik)")
    ax.set_ylabel("Probabilitas")
    ax.grid(alpha=.2)
    leg = ax.legend(frameon=False, ncol=len(classes), loc="upper center",
                    bbox_to_anchor=(0.5, 1.18))
    for t in leg.get_texts():
        t.set_color("#94a3b8")
    plot_style(fig, [ax])
    fig.tight_layout()
    return fig


def fig_confusion(cm, labels):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#0f172a",
                    fontweight="bold")
    plot_style(fig, [ax])
    fig.tight_layout()
    return fig


def prob_bars_html(probs, classes):
    order = np.argsort(probs)[::-1]
    html = ""
    for i in order:
        m = meta_of(classes[i])
        pct = probs[i] * 100
        html += f"""
        <div class="pbar-row">
          <div class="pbar-head"><span>{m['emoji']} {m['label']}</span><span>{pct:.1f}%</span></div>
          <div class="pbar-track"><div class="pbar-fill" style="width:{pct:.1f}%;background:{m['color']};"></div></div>
        </div>"""
    return html


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Pengaturan")
    confidence_threshold = st.slider(
        "Ambang confidence peringatan", 0.30, 0.90, 0.55, 0.05,
        help="Prediksi di bawah ambang ini akan diberi peringatan.",
    )
    show_wave = st.checkbox("Tampilkan waveform", True)
    show_mel = st.checkbox("Tampilkan Mel spectrogram", True)
    show_timeline = st.checkbox("Tampilkan grafik per segmen", True)

    st.divider()
    st.markdown("## 🧠 Tentang Model")
    st.markdown(
        f"""
- **Arsitektur:** 2D CNN  
- **Input:** Mel Spectrogram ({N_MELS} mel)  
- **Sampling rate:** {SAMPLE_RATE:,} Hz  
- **Durasi segmen:** {DURATION_SECONDS} detik  
- **Dataset:** ESC-50 (120 klip)  
- **Kelas:** Rain, Thunderstorm, Wind
"""
    )
    st.caption(
        "Ambang confidence hanya memberi peringatan; bukan detektor otomatis "
        "untuk suara di luar tiga kelas."
    )

# ---------------------------------------------------------
# Hero
# ---------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <h1>Weather Sound Recognition</h1>
  <p>Kenali suara cuaca dari rekaman audio. Model CNN menganalisis Mel Spectrogram
  untuk mengklasifikasikan suara menjadi hujan, badai petir, atau angin.</p>
  <div class="chips">
    <span class="chip">🌧️ Rain</span>
    <span class="chip">⛈️ Thunderstorm</span>
    <span class="chip">💨 Wind</span>
    <span class="chip">CNN • Mel Spectrogram</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Muat model
# ---------------------------------------------------------
try:
    model, mean, std, classes = load_artifacts()
except Exception as error:
    st.error(f"Model belum siap: {error}")
    st.info(
        "Pastikan folder `models/` berisi **weather_cnn.keras**, "
        "**weather_mean.npy**, **weather_std.npy**, dan **classes.json**."
    )
    st.stop()

tab_identify, tab_perf, tab_about = st.tabs(
    ["🎧 Identifikasi Suara", "📊 Performa Model", "ℹ️ Tentang & Panduan"]
)

# =========================================================
# TAB 1 — Identifikasi
# =========================================================
with tab_identify:
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.markdown("### 1️⃣ Unggah rekaman")
        uploaded_file = st.file_uploader(
            "Seret & lepas file audio di sini",
            type=["wav", "mp3", "flac", "ogg", "m4a"],
            help="Disarankan WAV. Audio akan diubah menjadi mono 22.05 kHz.",
            label_visibility="collapsed",
        )
    with right:
        st.markdown("### Cara kerja singkat")
        st.markdown(
            """
<div class="step"><div class="n">1</div><div>Audio dipotong menjadi segmen 5 detik.</div></div>
<div class="step"><div class="n">2</div><div>Tiap segmen diubah ke Mel Spectrogram lalu dinormalisasi.</div></div>
<div class="step"><div class="n">3</div><div>CNN memprediksi; probabilitas semua segmen dirata-rata.</div></div>
""",
            unsafe_allow_html=True,
        )

    if uploaded_file is None:
        st.markdown("&nbsp;")
        c1, c2, c3 = st.columns(3)
        for col, key in zip((c1, c2, c3), ("rain", "thunderstorm", "wind")):
            m = CLASS_META[key]
            col.markdown(
                f"""<div class="card" style="border-top:4px solid {m['color']}">
                <h4>{m['emoji']} {m['label']}</h4><p>{m['desc']}</p></div>""",
                unsafe_allow_html=True,
            )
        st.info("⬆️ Unggah file audio untuk memulai analisis.")
    else:
        audio_bytes = uploaded_file.getvalue()
        with left:
            st.audio(audio_bytes)
            run = st.button(
                "🔍 Identifikasi Suara", type="primary", use_container_width=True
            )

        file_key = f"{uploaded_file.name}-{len(audio_bytes)}"
        if run:
            with st.spinner("Memproses audio dan menjalankan prediksi CNN..."):
                try:
                    st.session_state["result"] = predict_audio(
                        audio_bytes, model, mean, std, classes
                    )
                    st.session_state["result_key"] = file_key
                except Exception as error:
                    st.session_state.pop("result", None)
                    st.error(
                        "Audio gagal diproses. Coba gunakan file WAV/FLAC yang valid. "
                        f"Detail: {error}"
                    )

        result = st.session_state.get("result")
        if result is not None and st.session_state.get("result_key") == file_key:
            st.divider()
            m = meta_of(result["prediction"])

            # Kartu hasil + probabilitas
            r1, r2 = st.columns([1, 1], gap="large")
            with r1:
                st.markdown(
                    f"""
                <div class="result-card" style="background:linear-gradient(135deg,{m['color']} 0%, #0f172a 130%);">
                  <div class="emoji">{m['emoji']}</div>
                  <div class="kicker">Prediksi dominan</div>
                  <div class="title">{m['label']}</div>
                  <div class="desc">{m['desc']}</div>
                </div>""",
                    unsafe_allow_html=True,
                )
            with r2:
                st.markdown("#### Probabilitas setiap kelas")
                st.markdown(
                    prob_bars_html(result["probabilities"], result["classes"]),
                    unsafe_allow_html=True,
                )

            # KPI
            st.markdown("&nbsp;")
            k1, k2, k3, k4 = st.columns(4)
            seg_df = pd.DataFrame(result["segments"])
            agree = (seg_df["Prediksi"] == result["prediction"]).mean() * 100
            for col, val, lab in (
                (k1, f"{result['confidence']:.1%}", "Confidence rata-rata"),
                (k2, f"{result['duration']:.1f} s", "Durasi audio"),
                (k3, str(len(seg_df)), "Jumlah segmen"),
                (k4, f"{agree:.0f}%", "Segmen sepakat"),
            ):
                col.markdown(
                    f'<div class="kpi"><div class="v">{val}</div><div class="l">{lab}</div></div>',
                    unsafe_allow_html=True,
                )

            if result["confidence"] < confidence_threshold:
                st.warning(
                    "⚠️ Confidence di bawah ambang yang dipilih. Periksa hasil dengan "
                    "hati-hati; model tetap hanya memilih di antara tiga kelas yang dipelajari."
                )
            else:
                st.success("✅ Prediksi selesai dengan confidence di atas ambang.")

            # Visualisasi
            st.markdown("### 📈 Visualisasi Audio")
            if show_wave:
                st.markdown("**Waveform**")
                st.pyplot(fig_waveform(result["audio"], m["color"]), use_container_width=True)
            if show_mel:
                st.markdown("**Mel Spectrogram**")
                st.pyplot(fig_mel(result["audio"]), use_container_width=True)
            if show_timeline and len(seg_df) > 1:
                st.markdown("**Probabilitas per segmen**")
                st.pyplot(
                    fig_timeline(result["segment_probs"], result["classes"]),
                    use_container_width=True,
                )

            # Tabel segmen
            st.markdown("### 🧩 Prediksi per Segmen")
            show_df = seg_df.copy()
            show_df["Prediksi"] = show_df["Prediksi"].map(
                lambda c: f"{meta_of(c)['emoji']} {meta_of(c)['label']}"
            )
            st.dataframe(
                show_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0, format="%.1f%%"
                    )
                    if False
                    else st.column_config.NumberColumn("Confidence", format="%.3f")
                },
            )

            export = seg_df.copy()
            for i, c in enumerate(result["classes"]):
                export[f"prob_{c}"] = result["segment_probs"][:, i]
            st.download_button(
                "⬇️ Unduh hasil (CSV)",
                export.to_csv(index=False).encode("utf-8"),
                file_name=f"hasil_{Path(uploaded_file.name).stem}.csv",
                mime="text/csv",
            )
            st.caption(
                "Prediksi dominan dihitung dari rata-rata probabilitas seluruh segmen. "
                "Confidence bukan probabilitas terkalibrasi dan tidak menjamin "
                "identifikasi cuaca yang sebenarnya."
            )

# =========================================================
# TAB 2 — Performa Model
# =========================================================
with tab_perf:
    st.markdown("### 📊 Perbandingan Model (5-Fold Cross-Validation)")
    st.caption("Hasil evaluasi dari notebook pada 120 klip audio ESC-50 (40 per kelas).")

    best = MODEL_COMPARISON.sort_values("F1-Score", ascending=False).iloc[0]
    p1, p2, p3 = st.columns(3)
    p1.metric("Model terbaik", best["Model"])
    p2.metric("Accuracy", f"{best['Accuracy']:.1%}")
    p3.metric("F1-Score", f"{best['F1-Score']:.1%}")

    cc1, cc2 = st.columns([1.2, 1], gap="large")
    with cc1:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        xs = np.arange(len(MODEL_COMPARISON))
        w = 0.36
        b1 = ax.bar(xs - w / 2, MODEL_COMPARISON["Accuracy"], w, label="Accuracy", color="#3b82f6")
        b2 = ax.bar(xs + w / 2, MODEL_COMPARISON["F1-Score"], w, label="F1-Score", color="#8b5cf6")
        ax.set_xticks(xs)
        ax.set_xticklabels(MODEL_COMPARISON["Model"], fontsize=9)
        ax.set_ylim(0.6, 1.0)
        for b in list(b1) + list(b2):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                    f"{b.get_height():.2f}", ha="center", fontsize=8, color="#94a3b8")
        leg = ax.legend(frameon=False)
        for t in leg.get_texts():
            t.set_color("#94a3b8")
        plot_style(fig, [ax])
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
    with cc2:
        st.dataframe(
            MODEL_COMPARISON.style.format({"Accuracy": "{:.2%}", "F1-Score": "{:.2%}"}),
            hide_index=True,
            use_container_width=True,
        )
        st.info(
            "Random Forest (fitur MFCC & statistik sinyal) unggul pada dataset kecil ini. "
            "CNN dipakai di aplikasi karena langsung belajar dari Mel Spectrogram "
            "dan berpotensi meningkat dengan data lebih banyak."
        )

    st.markdown("### 🔎 Detail Model CNN")
    d1, d2 = st.columns([1, 1.2], gap="large")
    with d1:
        st.markdown("**Confusion matrix**")
        st.pyplot(fig_confusion(CNN_CM, ["Rain", "Thunder", "Wind"]), use_container_width=True)
    with d2:
        st.markdown("**Classification report**")
        st.dataframe(CNN_REPORT, hide_index=True, use_container_width=True)
        st.warning(
            "Kelas **Wind** paling sulit dikenali (recall 55%) dan sering "
            "tertukar dengan Rain dan Thunderstorm."
        )

# =========================================================
# TAB 3 — Tentang
# =========================================================
with tab_about:
    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown("### 🎯 Tujuan")
        st.write(
            "Aplikasi ini mendemonstrasikan pengenalan suara lingkungan (cuaca) "
            "menggunakan Convolutional Neural Network pada Mel Spectrogram."
        )
        st.markdown("### 🗂️ Dataset")
        st.write(
            "ESC-50 — subset 3 kelas (rain, thunderstorm, wind), masing-masing 40 klip "
            "berdurasi 5 detik, tersebar dalam 5 fold."
        )
        st.markdown("### ⚙️ Pra-pemrosesan")
        st.markdown(
            f"""
- Resample ke **{SAMPLE_RATE:,} Hz**, mono  
- Segmentasi **{DURATION_SECONDS} detik** (zero-padding bila kurang)  
- Mel Spectrogram: `n_fft={N_FFT}`, `hop={HOP_LENGTH}`, `n_mels={N_MELS}`  
- Konversi ke dB, lalu normalisasi dengan mean/std data latih
"""
        )
    with a2:
        st.markdown("### 💡 Tips hasil terbaik")
        st.markdown(
            """
- Gunakan rekaman yang **jernih** tanpa suara latar lain (musik/percakapan).  
- Durasi minimal **5 detik** agar segmen terisi penuh.  
- Format **WAV/FLAC** memberi hasil paling konsisten.  
- Perhatikan kolom *Segmen sepakat* — nilai rendah berarti audio campuran.
"""
        )
        st.markdown("### ⚠️ Keterbatasan")
        st.markdown(
            """
- Model hanya mengenal **3 kelas**; suara lain tetap dipaksa masuk ke salah satunya.  
- Data latih kecil (120 klip), sehingga akurasi CNN ±81%.  
- Hasil bukan pengganti data cuaca resmi.
"""
        )

st.divider()
st.caption(
    "Model dilatih hanya pada tiga kelas ESC-50 (Rain, Thunderstorm, Wind). "
    "Suara lain dapat tetap dipaksa masuk ke salah satu kelas tersebut."
)
