# TugasBesar_MachineLearning ABDUL ROCHIM

# Aplikasi Prediksi Pembatalan Reservasi Hotel

## Teknologi
- Python + Flask untuk backend
- HTML, CSS untuk frontend
- Random Forest Classifier untuk model
- Dataset Hotel Booking Demand

## Persiapan
1. Unduh dataset Hotel Booking Demand dari Kaggle:
   https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
2. Ambil file `hotel_bookings.csv`.
3. Letakkan file tersebut di folder utama proyek (sejajar dengan `app.py` dan `train_model.py`).

## Instalasi dan menjalankan (Windows)
Buka terminal VS Code di folder proyek, lalu jalankan:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python app.py
```

Jika proses training berhasil, file `hotel_cancellation_model.pkl` akan dibuat otomatis.
Kemudian buka alamat yang muncul di terminal, biasanya http://127.0.0.1:5000.

## Catatan
- Training model dilakukan sebelum aplikasi dijalankan.
- Akurasi dan laporan evaluasi akan tampil di terminal setelah training.
- Kategori input pada formulir dibuat untuk kategori umum dalam dataset. Jika dataset yang digunakan memiliki kategori berbeda, sesuaikan pilihan di `app.py`.
