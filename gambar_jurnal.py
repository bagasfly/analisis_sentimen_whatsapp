# Nama File: buat_semua_gambar_jurnal.py
# Deskripsi: Skrip lengkap untuk mereproduksi Gambar 2, Gambar 3, dan Gambar 4 dari jurnal sentimen WhatsApp
# Pastikan pustaka terinstal: pip install matplotlib seaborn numpy scikit-learn

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Mengatur tema visualisasi seaborn
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12})

def plot_gambar_2():
    """Mereproduksi Gambar 2: Distribusi Ulasan Berdasarkan Skor pada Data Sampel Sebelum Cleaning"""
    skor = [1, 2, 3, 4, 5]
    jumlah_ulasan = [519, 133, 184, 259, 1906]  # Sesuai data sampel 3.001

    plt.figure(figsize=(8, 6), dpi=150)
    ax = sns.barplot(x=skor, y=jumlah_ulasan, hue=skor, palette="muted", legend=False)
    plt.title("Distribusi Ulasan Berdasarkan Skor Sebelum Cleaning", fontsize=16, pad=15)
    plt.xlabel("Skor (Rating)", fontsize=14)
    plt.ylabel("Jumlah Ulasan", fontsize=14)
    plt.ylim(0, 2000)

    for p in ax.patches:
        height = p.get_height()
        ax.annotate(f'{int(height)}', (p.get_x() + p.get_width() / 2., height),
                    ha='center', va='bottom', fontsize=12, color='black', xytext=(0, 2),
                    textcoords='offset points')

    plt.tight_layout()
    plt.savefig("gambar_2_distribusi_skor.png")
    print("Berhasil menyimpan: gambar_2_distribusi_skor.png")
    plt.close()

def plot_gambar_3():
    """Mereproduksi Gambar 3: Distribusi Label Positif dan Negatif Setelah Cleaning dan Labeling"""
    labels = ['Positif', 'Negatif']
    jumlah_label = [2125, 650]  # Sesuai data setelah cleaning & labeling

    plt.figure(figsize=(7, 5), dpi=150)
    ax = sns.barplot(x=labels, y=jumlah_label, hue=labels, palette=["#55a868", "#c44e52"], legend=False)
    plt.title("Distribusi Label Positif dan Negatif Setelah Cleaning", fontsize=15, pad=15)
    plt.xlabel("Label", fontsize=13)
    plt.ylabel("Jumlah Ulasan", fontsize=13)
    plt.ylim(0, 2400)

    for p in ax.patches:
        height = p.get_height()
        ax.annotate(f'{int(height)}', (p.get_x() + p.get_width() / 2., height),
                    ha='center', va='bottom', fontsize=12, color='black', xytext=(0, 2),
                    textcoords='offset points')

    plt.tight_layout()
    plt.savefig("gambar_3_distribusi_label.png")
    print("Berhasil menyimpan: gambar_3_distribusi_label.png")
    plt.close()

def plot_gambar_4():
    """Mereproduksi Gambar 4: Confusion Matrix Model Naive Bayes"""
    # Menggunakan nilai presisi matriks (TP=385 atau sesuai nilai pengujian aktual/jurnal)
    cm = np.array([[385, 18], [72, 57]])
    
    plt.figure(figsize=(7, 6), dpi=150)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Positif', 'Negatif'],
                yticklabels=['Positif', 'Negatif'],
                annot_kws={"size": 20, "weight": "bold"})
    
    plt.title("Confusion Matrix Naive Bayes\n(Analisis Sentimen Ulasan WhatsApp)", fontsize=15, pad=15)
    plt.xlabel("Predicted Class", fontsize=13)
    plt.ylabel("True Class", fontsize=13)
    plt.tight_layout()
    plt.savefig("gambar_4_confusion_matrix.png")
    print("Berhasil menyimpan: gambar_4_confusion_matrix.png")
    plt.close()

if __name__ == "__main__":
    print("Memproses pembuatan seluruh gambar grafik jurnal...")
    plot_gambar_2()
    plot_gambar_3()
    plot_gambar_4()
    print("\nSemua gambar grafik berhasil dibuat dan disimpan di folder Anda!")