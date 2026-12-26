# 🚨 SIGAP-OWTL Streamlit App (Multi-User)

Aplikasi web **Streamlit** untuk penelitian **SIGAP-OWTL** (*Sistem Tanggap Darurat Bencana dan Prioritas Respons berbasis XLM-RoBERTa dan Open World Machine Learning*) dengan **3 tipe pengguna** dan gaya antarmuka berbeda:

1. **📱 Masyarakat Umum (`?role=warga`)** — Portal laporan cepat bergaya **PWA responsif** (mobile & desktop), tanpa login/auth, tanpa sidebar, tombol cepat 1-ketuk, isian sederhana, kartu nomor tiket instan, dan pelacakan status laporan.
2. **🚨 BPBD & Basarnas (`?role=petugas`)** — **Command Center Dashboard** yang ringkas dan padat untuk pemantauan real-time, peta sebaran prioritas, antrean segera tanggap, validasi Klaster Unknown (OWML), penugasan tiket, dan audit log (dilindungi login username & password).
3. **🔬 Admin & Pengembang (`?role=pengembang`)** — **Admin & Research Lab** lengkap untuk bedah logit/Energy/Softmax, simulasi sensitivitas ambang batas, benchmark Tahap 1 & 2, uji batch CSV + histogram Energy, inspeksi 6 tabel basis data SQLite, serta manajemen akun Petugas & Admin (dilindungi login Admin).

## Struktur Proyek

- `app.py` — Router multi-user (`?role=warga|petugas|pengembang`), gerbang akses ringan, dan kontrol sidebar per peran.
- `styles.py` — Meta PWA (`manifest.json`, viewport/theme-color) dan CSS terpisah untuk setiap tipe pengguna.
- `views/warga_portal.py` — Tampilan portal warga responsif PWA.
- `views/petugas_dashboard.py` — Tampilan dashboard operasional BPBD & Basarnas.
- `views/pengembang_lab.py` — Tampilan lab evaluasi & riset model pengembang.
- `database.py` — Basis data SQLite (`sigap_owtl.db`) dengan 6 tabel relasional (`laporan`, `prediksi`, `klaster_unknown`, `label_petugas`, `log_petugas`, `registri_model`).
- `model_engine.py` — Loader `xlm-roberta-base`, perhitungan Free Energy Score, inferensi OWML, dan fallback **Mode Simulasi UI**.
- `data_store.py` — Koordinat wilayah Lampung, 8 kelas dikenal, serta metrik eksperimen lengkap.
- `.streamlit/config.toml` & `static/` — Konfigurasi *static serving* dan Web App Manifest PWA (`manifest.json`, `icon.svg`).

## Cara Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Untuk membuka langsung masing-masing portal via URL:
- Portal Warga (PWA): `http://localhost:8501/?role=warga`
- Dashboard BPBD / Basarnas: `http://localhost:8501/?role=petugas`
- Lab Pengembang: `http://localhost:8501/?role=pengembang`
