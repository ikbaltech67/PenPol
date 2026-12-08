import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================================
# 1. PERSIAPAN DATASET GAMBAR & LABEL BUNGA
# ==========================================================
dataset_info = [
    {"knn_bunga": "bunga_1.jpeg", "jenis": "Bunga Mondokaki (Putih)", "kelopak": 5},
    {"knn_bunga": "bunga_2.jpeg", "jenis": "Bunga Kembang Sepatu (Merah)", "kelopak": 5},
    {"knn_bunga": "bunga_3.jpeg", "jenis": "Bunga Alamanda (Kuning)", "kelopak": 5},
    {"knn_bunga": "bunga_4.jpeg", "jenis": "Bunga Kencana Ungu (Ungu)", "kelopak": 5},
    {"knn_bunga": "bunga_5.jpeg", "jenis": "Bunga Adam Hawa (Pink)", "kelopak": 3},
    {"knn_bunga": "bunga_6.jpeg", "jenis": "Bunga Tembelekan (Oranye)", "kelopak": 4},
]

# ==========================================================
# 2. FUNGSI EKSTRAKSI FITUR WARNA (RGB, HSV) & KELOPAK
# ==========================================================
def extract_features_from_image(img_path, default_kelopak=5):
    """
    Membaca citra bunga dan mengekstrak 7 fitur morfologi/warna:
    Mean R, Mean G, Mean B, Mean Hue, Mean Saturation, Mean Value, dan Jumlah Kelopak
    """
    img = cv2.imread(img_path)
    if img is None:
        print(f"Peringatan: File {img_path} tidak ditemukan! Mengembalikan fitur default.")
        return [0, 0, 0, 0, 0, 0, default_kelopak]
    
    h, w, _ = img.shape
    # Crop 30% area tengah citra (Region of Interest / ROI bunga)
    crop = img[int(h*0.35):int(h*0.65), int(w*0.35):int(w*0.65)]
    
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    crop_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    
    r_mean = np.mean(crop_rgb[:, :, 0])
    g_mean = np.mean(crop_rgb[:, :, 1])
    b_mean = np.mean(crop_rgb[:, :, 2])
    
    hue_mean = np.mean(crop_hsv[:, :, 0])
    sat_mean = np.mean(crop_hsv[:, :, 1])
    val_mean = np.mean(crop_hsv[:, :, 2])
    
    return [round(r_mean, 2), round(g_mean, 2), round(b_mean, 2), 
            round(hue_mean, 2), round(sat_mean, 2), round(val_mean, 2), default_kelopak]

# Ekstraksi fitur untuk seluruh dataset
rows = []
for item in dataset_info:
    feats = extract_features_from_image(item["knn_bunga"], item["kelopak"])
    rows.append({
        "Nama_File": item["knn_bunga"],
        "Jenis_Bunga": item["jenis"],
        "R_mean": feats[0],
        "G_mean": feats[1],
        "B_mean": feats[2],
        "Hue": feats[3],
        "Sat": feats[4],
        "Val": feats[5],
        "Jumlah_Kelopak": feats[6]
    })

df = pd.DataFrame(rows)
print("\n=== MATRIKS DATASET FITUR BUNGA ===")
print(df[["Nama_File", "Jenis_Bunga", "R_mean", "G_mean", "Hue", "Jumlah_Kelopak"]])

# ==========================================================
# 3. PREPROCESSING & NORMALISASI MIN-MAX
# ==========================================================
feature_cols = ["R_mean", "G_mean", "B_mean", "Hue", "Sat", "Val", "Jumlah_Kelopak"]
X = df[feature_cols]
y = df["Jenis_Bunga"]

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================================
# 4. PEMODELAN & PELATIHAN KNN (MURNI METODE KNN)
# ==========================================================
k_value = 1  # Menggunakan K=1 untuk dataset sampel unik per kelas
knn_model = KNeighborsClassifier(n_neighbors=k_value, metric='euclidean')

# Training / Pelatihan KNN
knn_model.fit(X_scaled, y)

# Prediksi ulang data latih
y_pred = knn_model.predict(X_scaled)

# ==========================================================
# 5. EVALUASI MODEL
# ==========================================================
accuracy = accuracy_score(y, y_pred)
print(f"\nAkurasi Training KNN (K={k_value}): {accuracy * 100:.2f}%")
print("\nLaporan Klasifikasi:\n", classification_report(y, y_pred))

# ==========================================================
# 6. PENGUJIAN DATA UJI BARU (TESTING SAMPLING)
# ==========================================================
# Contoh sampel uji baru: Bunga berwarna ungu dengan 5 kelopak
sample_test = np.array([[160.0, 98.0, 170.0, 130.0, 125.0, 180.0, 5]])
sample_test_scaled = scaler.transform(sample_test)

pred_result = knn_model.predict(sample_test_scaled)

print("\n=== HASIL UJI COBA KLASIFIKASI DATA BARU ===")
print(f"Fitur Input Uji  : {sample_test[0]}")
print(f"Hasil Prediksi KNN : {pred_result[0]}")

# ==========================================================
# 7. VISUALISASI CONFUSION MATRIX
# ==========================================================
plt.figure(figsize=(7, 5))
cm = confusion_matrix(y, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=np.unique(y), yticklabels=np.unique(y))
plt.title(f'Confusion Matrix Klasifikasi KNN Bunga (K={k_value})')
plt.xlabel('Prediksi Model')
plt.ylabel('Kelas Aktual')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()