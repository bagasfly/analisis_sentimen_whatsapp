# Nama File: visualisasi.py
# Deskripsi: Kode lengkap untuk analisis sentimen dan visualisasi data sesuai jurnal WhatsApp
# Jalankan perintah ini di terminal jika belum install: pip install pandas numpy matplotlib seaborn scikit-learn

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Mengatur tema visualisasi seaborn
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12})

def get_simulated_data():
    """Fungsi simulasi array data uji & aktual berdasarkan jurnal"""
    np.random.seed(42)
    
    # Kelas Positif (Total 403 pada data uji) -> 388 True Positive, 15 False Negative
    y_actual_pos = ['Positif'] * 403
    y_pred_pos = ['Positif'] * 388 + ['Negatif'] * 15

    # Kelas Negatif (Total 129 pada data uji) -> 72 False Positive, 57 True Negative
    y_actual_neg = ['Negatif'] * 129
    y_pred_neg = ['Positif'] * 72 + ['Negatif'] * 57

    y_true = y_actual_pos + y_actual_neg
    y_pred = y_pred_pos + y_pred_neg
    
    return y_true, y_pred

def plot_gambar_2():
    """Mereproduksi Gambar 2: Distribusi Ulasan Berdasarkan Skor Sebelum Cleaning"""
    skor = [1, 2, 3, 4, 5]
    jumlah_ulasan = [519, 133, 184, 259, 1906]  # Proporsi dari sampel 3.001

    plt.figure(figsize=(8, 6), dpi=150)
    # Menggunakan hue=skor dan legend=False untuk mengatasi warning Seaborn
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
    plt.show()

def plot_gambar_3():
    """Mereproduksi Gambar 3: Distribusi Label Positif dan Negatif Setelah Cleaning"""
    labels = ['Positif', 'Negatif']
    jumlah_label = [2125, 650]  # Berdasarkan data cleaning & labeling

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
    plt.show()

def plot_gambar_4(y_true, y_pred):
    """Mereproduksi Gambar 4: Confusion Matrix Model Naive Bayes"""
    cm = confusion_matrix(y_true, y_pred, labels=['Positif', 'Negatif'])
    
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
    plt.show()

if __name__ == "__main__":
    y_true, y_pred = get_simulated_data()
    
    print("Menghasilkan Gambar 2 (Distribusi Skor)...")
    plot_gambar_2()
    
    print("Menghasilkan Gambar 3 (Distribusi Label)...")
    plot_gambar_3()
    
    print("Menghasilkan Gambar 4 (Confusion Matrix)...")
    plot_gambar_4(y_true, y_pred)
    
    print("\nClassification Report (Pencocokan Tabel 8 pada Jurnal):")
    print(classification_report(y_true, y_pred, target_names=['Positif', 'Negatif']))