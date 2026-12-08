# Weather Sound Recognition

Aplikasi klasifikasi audio lingkungan menjadi tiga kelas: `rain`, `thunderstorm`, dan `wind`, menggunakan CNN 2D berbasis Mel Spectrogram dan Streamlit.

## 1. Struktur Repository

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
    ├── weather_mean.npy
    ├── weather_std.npy
    └── classes.json
```

## 2. Dataset yang Dibutuhkan

Unduh dataset ESC-50 original dari:

https://github.com/karoldvl/ESC-50

Salin folder `audio/` dan file `esc50.csv` dari dataset ke dalam folder `data/` sesuai struktur repository.

File yang dibutuhkan:
- `data/audio/`: file audio WAV original dari ESC-50.
- `data/meta/esc50.csv`: metadata yang berisi nama file, label, dan fold.

Script hanya menggunakan tiga kategori:
- `rain`
- `thunderstorm`
- `wind`

Setiap kelas pada dataset ESC-50 original memiliki 40 sampel, sehingga total terdapat 120 sampel untuk ketiga kelas.

## 3. Membuat Model dan Artefak

Buat virtual environment (opsional tetapi disarankan), kemudian instal dependensi:

```bash
pip install -r requirements.txt
```

Jalankan training model:

```bash
python train_model.py
```

Script akan menghasilkan empat artefak yang diperlukan aplikasi:

- `models/weather_cnn.keras`: model CNN terlatih.
- `models/weather_mean.npy`: nilai mean untuk normalisasi Mel Spectrogram.
- `models/weather_std.npy`: nilai standard deviation untuk normalisasi Mel Spectrogram.
- `models/classes.json`: urutan label kelas output model.

**Catatan:** Model deployment dilatih menggunakan seluruh 120 sampel terpilih, dengan asumsi setiap kelas memiliki 40 sampel. Evaluasi performa model harus dilakukan secara terpisah menggunakan prosedur evaluasi yang sesuai, misalnya predefined 5-fold cross-validation pada ESC-50. Akurasi training model deployment tidak boleh dilaporkan sebagai akurasi testing.

## 4. Menjalankan Streamlit

Jalankan aplikasi menggunakan perintah:

```bash
streamlit run app.py
```

Buka URL lokal yang ditampilkan Streamlit, biasanya:

```text
http://localhost:8501
```

Aplikasi mendukung unggahan file WAV, MP3, FLAC, OGG, dan M4A. Dukungan format selain WAV bergantung pada decoder audio yang tersedia di lingkungan aplikasi. Format WAV direkomendasikan.

## 5. Cara Kerja Aplikasi

1. Audio yang diunggah dikonversi menjadi mono dengan sampling rate 22.050 Hz.
2. Audio dibagi menjadi segmen berdurasi 5 detik.
3. Segmen terakhir yang memiliki durasi kurang dari 5 detik diproses sesuai aturan segmentasi aplikasi. Sisa audio yang terlalu pendek (kurang dari 1 detik) dapat diabaikan apabila sudah terdapat segmen sebelumnya.
4. Setiap segmen dikonversi menjadi Mel Spectrogram menggunakan parameter yang sama dengan proses training, yaitu `N_FFT = 2048`, `HOP_LENGTH = 512`, dan `N_MELS = 64`.
5. Mel Spectrogram dinormalisasi menggunakan nilai mean dan standard deviation yang disimpan dalam `weather_mean.npy` dan `weather_std.npy`.
6. CNN menghasilkan probabilitas prediksi untuk ketiga kelas.
7. Aplikasi menampilkan hasil klasifikasi setiap segmen serta prediksi dominan berdasarkan rata-rata probabilitas seluruh segmen.

## 6. Keterbatasan

Model hanya mengenali tiga kelas yang digunakan selama training, yaitu `rain`, `thunderstorm`, dan `wind`. Audio yang berasal dari kelas lain tetap berpotensi diklasifikasikan ke salah satu dari ketiga kelas tersebut.

Confidence score menunjukkan tingkat keyakinan relatif model terhadap kelas prediksi, bukan jaminan bahwa prediksi benar. Model juga belum dirancang untuk mendeteksi audio di luar distribusi data training (out-of-distribution).

Oleh karena itu, aplikasi perlu diuji menggunakan rekaman audio eksternal dengan kondisi yang beragam sebelum hasilnya digunakan untuk menarik kesimpulan.

## 7. Catatan Lisensi dan Data

Periksa ketentuan lisensi ESC-50 sebelum mendistribusikan dataset atau menggunakan proyek untuk tujuan komersial.

Hindari mengunggah seluruh dataset audio ke repository publik jika tidak diperlukan. Sebaiknya sertakan petunjuk pengunduhan dataset dan simpan file audio secara lokal.
