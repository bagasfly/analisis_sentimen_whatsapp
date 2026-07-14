# Nama File: dataset_simulasi.py
import numpy as np

def get_simulated_data():
    # Mengatur random seed agar hasil konsisten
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