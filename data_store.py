"""
Data statis, koordinat wilayah Lampung, contoh uji, dan metrik penelitian
untuk aplikasi SIGAP-OWTL (XLM-RoBERTa + Energy-based Open-World Machine Learning).
"""

APP_TITLE = "SIGAP-OWTL"
APP_SUBTITLE = "Sistem Tanggap Darurat Bencana dan Prioritas Respons Berbasis XLM-RoBERTa & Open World Machine Learning"

TEAM_MEMBERS = [
    {"nama": "Murnia Lestari", "nim": "26.55.1957"},
    {"nama": "Billy Kristian", "nim": "26.55.1025"},
    {"nama": "Faiz Al Azhar", "nim": "26.55.1028"},
    {"nama": "Muhammad Saiful Aji", "nim": "26.55.1972"},
]

LOKASI_LAMPUNG = {
    "Kotabumi, Lampung Utara": (-4.8260, 104.8830),
    "Way Halim, Bandar Lampung": (-5.3821, 105.2768),
    "Kalianda, Lampung Selatan": (-5.7419, 105.5925),
    "Metro Pusat, Kota Metro": (-5.1136, 105.3067),
    "Liwa, Lampung Barat": (-5.0195, 104.0628),
}

DEFAULT_ID2LABEL = {
    0: "peringatan_dan_saran",
    1: "pengungsi dan evakuasi",
    2: "kerusakan_infrastruktur_dan_utilitas",
    3: "orang_yang_terluka_atau_meninggal",
    4: "bukan_kemanusiaan",
    5: "informasi_relevan_lainnya",
    6: "upaya_penyelamatan_sukarelawan_atau_donasi",
    7: "simpati dan dukungan",
}

DEFAULT_ENERGY_THRESHOLD = -3.8539  # Ambang batas kalibrasi akhir (-3.854)

TICKET_STATUS_OPTIONS = ["Menunggu", "Diproses", "Selesai"]

PRIORITY_OPTIONS = [
    "🔴 TINGGI (Segera Tanggap)",
    "🔴 TINGGI (Verifikasi Bahaya Baru)",
    "🟡 SEDANG (Tindak Lanjut)",
    "🟢 RENDAH (Arsip)",
]

EXAMPLE_REPORTS = [
    {
        "label": "Evakuasi Banjir (Known)",
        "teks": "Warga desa mulai dievakuasi ke posko pengungsian karena banjir terus naik di Kotabumi",
        "lokasi": "Kotabumi, Lampung Utara",
    },
    {
        "label": "Kerusakan Infrastruktur (Known)",
        "teks": "Jembatan penghubung antar kecamatan putus total akibat gempa barusan",
        "lokasi": "Way Halim, Bandar Lampung",
    },
    {
        "label": "Semburan Lumpur / Bahaya Baru (Unknown OWML)",
        "teks": "Muncul semburan lumpur panas dan gas beracun dari retakan tanah setelah gempa",
        "lokasi": "Kalianda, Lampung Selatan",
    },
    {
        "label": "Anak Terpisah (Unknown - Orang Hilang)",
        "teks": "Mohon info jika ada yang melihat anak kecil berbaju merah terpisah dari orang tuanya sejak gempa",
        "lokasi": "Liwa, Lampung Barat",
    },
    {
        "label": "Simpati & Dukungan (Known - Rendah)",
        "teks": "Semoga keluarga yang terdampak bencana selalu diberikan ketabahan",
        "lokasi": "Metro Pusat, Kota Metro",
    },
]

INITIAL_REPORTS = [
    {
        "Waktu": "2 menit lalu",
        "Prioritas": "🔴 TINGGI (Segera Tanggap)",
        "skor_urut": 1,
        "Lokasi": "Kotabumi, Lampung Utara",
        "lat": -4.8260,
        "lon": 104.8830,
        "Isi Laporan": "Air sungai Way Rarem meluap ke pemukiman Kotabumi, lansia butuh evakuasi segera.",
        "Kategori": "pengungsi dan evakuasi",
        "Skor Energy": -5.650,
        "Status": "Dikenali",
    },
    {
        "Waktu": "9 menit lalu",
        "Prioritas": "🟡 SEDANG (Tindak Lanjut)",
        "skor_urut": 2,
        "Lokasi": "Way Halim, Bandar Lampung",
        "lat": -5.3821,
        "lon": 105.2768,
        "Isi Laporan": "Jembatan penghubung terputus akibat banjir deras, akses kendaraan lumpuh.",
        "Kategori": "kerusakan_infrastruktur_dan_utilitas",
        "Skor Energy": -4.910,
        "Status": "Dikenali",
    },
    {
        "Waktu": "15 menit lalu",
        "Prioritas": "🟢 RENDAH (Arsip)",
        "skor_urut": 3,
        "Lokasi": "Metro Pusat, Kota Metro",
        "lat": -5.1136,
        "lon": 105.3067,
        "Isi Laporan": "Semoga warga yang terdampak musibah selalu diberikan keselamatan dan ketabahan.",
        "Kategori": "simpati dan dukungan",
        "Skor Energy": -5.120,
        "Status": "Dikenali",
    },
]

# Ringkasan lengkap hasil eksperimen dari Slide 3-9 dan Notebook
RESEARCH_METRICS = {
    "dataset_info": {
        "sumber": "HumAID (53.531 tweet bahasa Inggris -> terjemahan & pembersihan Indonesia)",
        "total_bersih": 11050,
        "maks_per_kelas": 1200,
        "min_per_kelas": 250,
        "panjang_kata": "Rata-rata 22 kata | Median 19 | Maksimum 77",
        "known_classes": 8,
        "unknown_classes": ["Kebutuhan mendesak", "Orang hilang/ditemukan"],
    },
    "dataset_splits": {
        "train": 6720,
        "val": 1440,
        "closed_test": 1440,
        "unseen_test": 1450,
    },
    # Slide 5: Perbandingan Tahap 1 Transfer Learning (closed_test 1.440 data)
    "stage1_backbone": [
        {"Model": "XLM-RoBERTa", "Closed Accuracy": 0.766667, "Closed Macro F1": 0.758593, "Jenis": "Multibahasa"},
        {"Model": "IndoBERT", "Closed Accuracy": 0.763889, "Closed Macro F1": 0.754664, "Jenis": "Monolingual Indonesia"},
        {"Model": "mBERT", "Closed Accuracy": 0.756944, "Closed Macro F1": 0.752242, "Jenis": "Baseline Multibahasa"},
    ],
    # Slide 8: Perbandingan Tahap 2 OWML (2.890 open_world_test data)
    "stage2_owml": [
        {"Peringkat": 1, "Model": "XLM-RoBERTa", "Metode": "Energy", "AUROC": 0.7731, "AUPR": 0.7596, "FPR@95TPR": 0.7847},
        {"Peringkat": 2, "Model": "IndoBERT", "Metode": "OpenMax", "AUROC": 0.7222, "AUPR": 0.6947, "FPR@95TPR": 0.7688},
        {"Peringkat": 3, "Model": "XLM-RoBERTa", "Metode": "MSP", "AUROC": 0.7050, "AUPR": 0.6690, "FPR@95TPR": 0.8007},
        {"Peringkat": 4, "Model": "XLM-RoBERTa", "Metode": "OpenMax", "AUROC": 0.7048, "AUPR": 0.6268, "FPR@95TPR": 0.7944},
        {"Peringkat": 5, "Model": "IndoBERT", "Metode": "Energy", "AUROC": 0.6991, "AUPR": 0.6757, "FPR@95TPR": 0.8271},
        {"Peringkat": 6, "Model": "mBERT", "Metode": "MSP", "AUROC": 0.6939, "AUPR": 0.6591, "FPR@95TPR": 0.7556},
        {"Peringkat": 7, "Model": "mBERT", "Metode": "Energy", "AUROC": 0.6933, "AUPR": 0.6757, "FPR@95TPR": 0.7792},
        {"Peringkat": 8, "Model": "IndoBERT", "Metode": "MSP", "AUROC": 0.6919, "AUPR": 0.6534, "FPR@95TPR": 0.7924},
        {"Peringkat": 9, "Model": "mBERT", "Metode": "OpenMax", "AUROC": 0.6891, "AUPR": 0.6350, "FPR@95TPR": 0.7500},
    ],
    "notebook_auroc": 0.6827,
    "threshold_comparison": [
        {
            "Konfigurasi": "Persentil 92 (Awal Notebook)",
            "Energy Threshold": -3.5515,
            "Accuracy": 0.45,
            "Macro F1": 0.52,
            "Unknown Recall": 0.16,
            "Unknown Precision": 0.68,
            "Unknown F1": 0.26,
        },
        {
            "Konfigurasi": "Persentil 82 (Final / Prototipe)",
            "Energy Threshold": -3.8539,
            "Accuracy": 0.51,
            "Macro F1": 0.53,
            "Unknown Recall": 0.33,
            "Unknown Precision": 0.64,
            "Unknown F1": 0.44,
        },
    ],
    "per_class_final": [
        {"Kelas": "UNKNOWN_NEW_CLASS", "Precision": 0.64, "Recall": 0.33, "F1-Score": 0.44, "Support": 1450},
        {"Kelas": "bukan_kemanusiaan", "Precision": 0.52, "Recall": 0.42, "F1-Score": 0.47, "Support": 180},
        {"Kelas": "informasi_relevan_lainnya", "Precision": 0.28, "Recall": 0.04, "F1-Score": 0.08, "Support": 180},
        {"Kelas": "kerusakan_infrastruktur_dan_utilitas", "Precision": 0.65, "Recall": 0.82, "F1-Score": 0.73, "Support": 180},
        {"Kelas": "orang_yang_terluka_atau_meninggal", "Precision": 0.56, "Recall": 0.94, "F1-Score": 0.70, "Support": 180},
        {"Kelas": "pengungsi dan evakuasi", "Precision": 0.79, "Recall": 0.95, "F1-Score": 0.86, "Support": 180},
        {"Kelas": "peringatan_dan_saran", "Precision": 0.62, "Recall": 0.75, "F1-Score": 0.68, "Support": 180},
        {"Kelas": "simpati dan dukungan", "Precision": 0.38, "Recall": 0.77, "F1-Score": 0.51, "Support": 180},
        {"Kelas": "upaya_penyelamatan_sukarelawan_atau_donasi", "Precision": 0.22, "Recall": 0.76, "F1-Score": 0.34, "Support": 180},
    ],
}
