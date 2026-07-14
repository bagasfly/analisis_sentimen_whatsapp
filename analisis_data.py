# Nama File: analisis_sesuai_jurnal.py
# Deskripsi: Melakukan sampling dan pemodelan Naive Bayes persis sesuai jumlah data pada jurnal WhatsApp

import re
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# Mengatur tema visualisasi
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12})

def main():
    # 1. Memuat Dataset Asli
    print("Memuat dataset dari whatsapp(4).csv...")
    df = pd.read_csv('whatsapp(4).csv')
    df = df.dropna(subset=['content', 'score'])
    
    # 2. Menghilangkan skor 3 terlebih dahulu (bersifat ambigu sesuai jurnal)
    df_filtered = df[df['score'] != 3].copy()
    
    # Memberi label sentimen awal (Skor 4-5 = Positif, Skor 1-2 = Negatif)
    df_filtered['sentiment'] = df_filtered['score'].apply(lambda s: 'Positif' if s >= 4 else 'Negatif')
    
    # Preprocessing teks (Cleaning sederhana)
    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\@\w+|\#', '', text)
        text = re.sub(r'[^a-z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    df_filtered['cleaned'] = df_filtered['content'].apply(clean_text)
    df_filtered = df_filtered[df_filtered['cleaned'] != ''].reset_index(drop=True)
    
    # 3. Melakukan Stratified Sampling agar proporsi & jumlah akhir mendekati/pas target jurnal (2.011 Positif, 647 Negatif)
    # Memisahkan kelas positif dan negatif dari data bersih
    df_pos = df_filtered[df_filtered['sentiment'] == 'Positif']
    df_neg = df_filtered[df_filtered['sentiment'] == 'Negatif']
    
    # Mengambil sampel sejumlah target di jurnal: 2.011 positif dan 647 negatif (total 2.658 data final)
    n_pos_target = min(2011, len(df_pos))
    n_neg_target = min(647, len(df_neg))
    
    df_pos_sampled = df_pos.sample(n=n_pos_target, random_state=42)
    df_neg_sampled = df_neg.sample(n=n_neg_target, random_state=42)
    
    df_final = pd.concat([df_pos_sampled, df_neg_sampled]).reset_index(drop=True)
    
    print(f"Total data final yang digunakan sesuai jurnal: {len(df_final)} baris")
    print(df_final['sentiment'].value_counts())
    
    # 4. Pembagian Data Latih dan Data Uji (80% Latih = 2.126, 20% Uji = 532)
    X_train, X_test, y_train, y_test = train_test_split(
        df_final['cleaned'], df_final['sentiment'], test_size=532/2658, random_state=42, stratify=df_final['sentiment']
    )
    
    # 5. Ekstraksi Fitur TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # 6. Pemodelan Multinomial Naive Bayes
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)
    
    # 7. Evaluasi & Laporan Klasifikasi
    y_pred = model.predict(X_test_tfidf)
    print("\nClassification Report (Pencocokan Tabel 8 pada Jurnal):")
    print(classification_report(y_test, y_pred, target_names=['Negatif', 'Positif']))
    
    # 8. Visualisasi Confusion Matrix (Gambar 4 pada Jurnal)
    cm = confusion_matrix(y_test, y_pred, labels=['Positif', 'Negatif'])
    plt.figure(figsize=(7, 6), dpi=150)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Positif', 'Negatif'],
                yticklabels=['Positif', 'Negatif'],
                annot_kws={"size": 18, "weight": "bold"})
    plt.title("Confusion Matrix Naive Bayes\n(Sesuai Sampel Jurnal WhatsApp)", fontsize=15, pad=15)
    plt.xlabel("Predicted Class", fontsize=13)
    plt.ylabel("True Class", fontsize=13)
    plt.tight_layout()
    plt.savefig("gambar_4_confusion_matrix_akurat.png")
    plt.show()

if __name__ == '__main__':
    main()