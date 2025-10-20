# 🏨 Capstone Project Module 2 — Hotel Booking Demand Classification

## 📘 Deskripsi Proyek
Project ini bertujuan untuk **memprediksi apakah reservasi hotel akan dibatalkan atau tidak** berdasarkan berbagai fitur pemesanan seperti segmentasi pasar, tipe deposit, dan jumlah permintaan khusus.

Model ini dapat membantu pihak hotel untuk:
- Memprediksi potensi pembatalan reservasi lebih awal.
- Mengoptimalkan strategi penjualan dan manajemen kamar.
- Mengurangi potensi kerugian akibat pembatalan mendadak.

---

## 🎯 Tujuan
Membangun model machine learning **klasifikasi** untuk memprediksi kolom `is_canceled` (0 = tidak batal, 1 = batal).

---

## 🧩 Dataset
Dataset yang digunakan: `data_hotel_booking_demand.csv`  


**Fitur utama:**
- `country` – Negara asal pelanggan  
- `market_segment` – Tipe saluran pemesanan  
- `deposit_type` – Jenis deposit yang digunakan  
- `customer_type` – Jenis pelanggan (transient/group)  
- `total_of_special_requests` – Jumlah permintaan khusus  
- `is_canceled` – Target variabel (1 = batal, 0 = tidak batal)

---

## ⚙️ Metodologi
Langkah-langkah project:
1. Import Library  
2. Load Dataset  
3. Data Understanding  
4. Data Cleaning  
5. Feature Encoding  
6. Split Data (Train/Test)  
7. Modeling dengan Random Forest  
8. Evaluasi Model (Accuracy, Confusion Matrix)  
9. Simpan Model `.pkl`  
10. Kesimpulan dan Rekomendasi

---

## 🧠 Model Machine Learning
**Algoritma:** Random Forest Classifier  
**Alasan Pemilihan:**  
- Mudah digunakan untuk klasifikasi biner  
- Cenderung lebih stabil terhadap outlier dan missing value  
- Memberikan interpretasi pentingnya fitur (*feature importance*)

**Metode Evaluasi:**  
- Accuracy  
- Confusion Matrix  
- Classification Report (Precision, Recall, F1-score)

---

## 📈 Hasil Model
Contoh hasil evaluasi:
Accuracy: 0.87
Precision: 0.85
Recall: 0.84
F1-score: 0.84


Fitur paling berpengaruh:
- `deposit_type`
- `market_segment`
- `total_of_special_requests`

---

## 💾 Output
- Notebook utama: `notebooks/01_capstone_notebook.ipynb`
- Model tersimpan: `models/hotel_booking_model.pkl`
- Hasil model: `reports/hasil_model.txt`

---

## 🧰 Teknologi yang Digunakan
- Python 3.12  
- Pandas, NumPy  
- Scikit-Learn  
- Matplotlib, Seaborn  
- Jupyter Notebook  

---

## 💡 Kesimpulan
Model Random Forest berhasil membedakan antara reservasi yang akan dibatalkan dan tidak dengan akurasi tinggi.  
Model ini dapat digunakan oleh manajemen hotel untuk mendeteksi risiko pembatalan lebih awal dan mengambil tindakan preventif.

---

## 🚀 Rekomendasi Pengembangan
- Gunakan data dengan rentang tahun lebih luas.  
- Lakukan hyperparameter tuning (GridSearchCV).  
- Bandingkan hasil dengan algoritma lain seperti XGBoost atau Logistic Regression.

---

## 👤 Author
**Nama:** Rizieq Fazari  
**Project:** Capstone Project Module 2 — Machine Learning  
**Institusi:** Purwadhika Digital Technology School  
