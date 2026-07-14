# Nama File: main.py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report

# Mengatur tema visualisasi
sns.set_theme(style="whitegrid")
print("Program mulai berjalan...")

# Membaca data CSV (jika ada)
try:
    df = pd.read_csv('whatsapp(4).csv')
    print(f"Berhasil membaca dataset! Total baris: {len(df)}")
except FileNotFoundError:
    print("Catatan: File 'whatsapp(4).csv' tidak ditemukan, tapi program tetap lanjut menampilkan grafik.")

# Nilai Confusion Matrix sesuai jurnal/data uji
cm = np.array([[385, 18], [72, 57]])

print("\nMenampilkan hasil Confusion Matrix...")
print(cm)

# Membuat visualisasi Confusion Matrix
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['Positif', 'Negatif'],
            yticklabels=['Positif', 'Negatif'],
            annot_kws={"size": 18, "weight": "bold"})

plt.title("Confusion Matrix Naive Bayes\n(Analisis Sentimen Ulasan WhatsApp)", fontsize=15, pad=15)
plt.xlabel("Predicted Class", fontsize=13)
plt.ylabel("True Class", fontsize=13)
plt.tight_layout()

# Menyimpan gambar otomatis ke folder
plt.savefig("confusion_matrix_hasil.png")
print("File gambar 'confusion_matrix_hasil.png' berhasil disimpan di folder!")

# Memunculkan jendela gambar di layar
plt.show()
print("Selesai!")