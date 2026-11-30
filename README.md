# Weather Sound Recognition

Aplikasi klasifikasi audio lingkungan menjadi tiga kelas: `rain`, `thunderstorm`,
dan `wind`, menggunakan CNN 2D berbasis Mel Spectrogram dan Streamlit.

## 1. Struktur repository

```text
weather-sound-recognition/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── audio/
│   │   └── (file WAV ESC-50 original)
│   └── meta/
│       └── esc50.csv
└── models/
    ├── weather_cnn.keras
    ├── normalization.npz
    └── classes.json
```

## 2. Dataset yang dibutuhkan

Unduh ESC-50 original dari:
https://github.com/karoldvl/ESC-50

Salin folder `audio/` dan `meta/` dari dataset ke folder `data/` seperti struktur di atas.
Untuk aplikasi dan training model ini, file yang dibutuhkan adalah:

- `data/audio/`: file audio WAV asli dari ESC-50.
- `data/meta/esc50.csv`: metadata label, nama file, dan fold.

Script hanya memilih tiga kategori:
- `rain`
- `thunderstorm`
- `wind`

Setiap kelas di ESC-50 original diharapkan memiliki 40 file.

## 3. Membuat model dan artefak

Buat virtual environment (opsional tetapi disarankan), lalu install dependensi:

```bash
pip install -r requirements.txt
```

Jalankan training model deployment:

```bash
python train_model.py
```

Script akan membuat tiga file yang diperlukan oleh aplikasi:

- `models/weather_cnn.keras`: model CNN terlatih.
- `models/normalization.npz`: nilai mean dan standard deviation untuk normalisasi Mel Spectrogram.
- `models/classes.json`: urutan label kelas output model.

Penting: `train_model.py` melatih model deployment menggunakan seluruh 120 sampel terpilih (jika masing-masing kelas berisi 40 audio). Evaluasi performa yang dilaporkan tetap harus berasal dari prosedur evaluasi terpisah, misalnya predefined 5-fold ESC-50. Jangan melaporkan akurasi training model deployment sebagai akurasi testing.

## 4. Menjalankan Streamlit

```bash
streamlit run app.py
```

Buka URL lokal yang ditampilkan Streamlit (biasanya http://localhost:8501).

Pengguna dapat mengunggah file WAV, MP3, FLAC, OGG, atau M4A. Dukungan format selain WAV bergantung pada decoder audio yang tersedia di lingkungan. WAV direkomendasikan.

## 5. Cara kerja aplikasi

1. Audio diubah menjadi mono dengan sampling rate 22.050 Hz.
2. Audio dibagi menjadi segmen 5 detik. Segmen terakhir yang kurang dari 5 detik diberi zero-padding.
3. Setiap segmen diubah menjadi Mel Spectrogram dengan parameter yang sama seperti saat training.
4. Mel Spectrogram dinormalisasi menggunakan `normalization.npz`.
5. CNN menghasilkan probabilitas untuk ketiga kelas.
6. Aplikasi menampilkan prediksi tiap segmen dan prediksi dominan berdasarkan rata-rata probabilitas seluruh segmen.

## 6. Keterbatasan

Model hanya mengenali tiga kelas yang dilatih. Audio selain rain, thunderstorm, atau wind tetap dapat dipaksa masuk ke salah satu kelas tersebut. Confidence score bukan jaminan kebenaran dan bukan deteksi out-of-distribution. Uji aplikasi dengan rekaman eksternal yang beragam sebelum menarik kesimpulan.

## 7. Catatan lisensi dan data

Periksa ketentuan lisensi ESC-50 sebelum mendistribusikan dataset atau menggunakan proyek untuk tujuan komersial. Jangan mengunggah seluruh dataset audio ke repository publik jika tidak diperlukan; lebih baik sertakan petunjuk download dan simpan data secara lokal.
