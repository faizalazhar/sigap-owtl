# 🚨 SIGAP-OWTL Streamlit App

Aplikasi web **Streamlit** untuk penelitian **SIGAP-OWTL** (*Sistem Tanggap Darurat Bencana dan Prioritas Respons berbasis XLM-RoBERTa dan Open World Machine Learning*).

## Struktur Proyek

- `app.py` — Antarmuka Streamlit (3 tab: *Lapor Kejadian Warga + Lacak Tiket*, *Dashboard Petugas BPBD/Basarnas*, dan *Evaluasi & Riset Model*).
- `database.py` — Implementasi basis data SQLite (`sigap_owtl.db`) dengan 6 tabel relasional sesuai rancangan DFD & Basis Data (`laporan`, `prediksi`, `klaster_unknown`, `label_petugas`, `log_petugas`, `registri_model`).
- `model_engine.py` — Modul pemuatan model `xlm-roberta-base`, perhitungan Free Energy Score $E(x) = -T \cdot \log \sum \exp(z_i / T)$, inferensi OWML, dan fallback **Mode Simulasi UI** bila folder bobot model belum tersedia.
- `data_store.py` — Koordinat wilayah Lampung, 8 kelas dikenal, metrik perbandingan Tahap 1 (XLM-RoBERTa, IndoBERT, mBERT) & Tahap 2 (Energy, OpenMax, MSP).
- `requirements.txt` — Daftar pustaka Python yang diperlukan.

## Cara Menjalankan

1. Masuk ke direktori proyek dan instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. *(Opsional untuk inferensi model asli)* Salin folder `model_sigap_final/` hasil training dari Google Colab (berisi bobot model, tokenizer, dan `owml_config.json`) ke dalam direktori ini. Jika belum ada, aplikasi otomatis berjalan dalam **Mode Simulasi UI**.
3. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
