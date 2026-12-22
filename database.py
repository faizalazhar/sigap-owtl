"""
Lapisan basis data SQLite untuk SIGAP-OWTL sesuai rancangan Slide 11 & Slide 13:
1. laporan
2. prediksi
3. klaster_unknown
4. label_petugas
5. log_petugas
6. registri_model
"""

import sqlite3
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from data_store import DEFAULT_ENERGY_THRESHOLD, INITIAL_REPORTS

DEFAULT_DB_PATH = "sigap_owtl.db"


def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_database(db_path: str = DEFAULT_DB_PATH) -> None:
    """Membuat 6 tabel relasional SIGAP-OWTL dan mengisi data awal bila masih kosong."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS registri_model (
                id_model INTEGER PRIMARY KEY AUTOINCREMENT,
                nama TEXT NOT NULL,
                versi TEXT NOT NULL,
                metrik_validasi TEXT NOT NULL,
                ambang_energy REAL NOT NULL,
                status_aktif INTEGER NOT NULL DEFAULT 1,
                waktu_dibuat TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS laporan (
                id_laporan INTEGER PRIMARY KEY AUTOINCREMENT,
                kode_tiket TEXT UNIQUE NOT NULL,
                teks TEXT NOT NULL,
                lokasi_nama TEXT NOT NULL,
                lintang REAL NOT NULL,
                bujur REAL NOT NULL,
                waktu_masuk TEXT NOT NULL,
                kanal TEXT NOT NULL DEFAULT 'Web Warga',
                status_tiket TEXT NOT NULL DEFAULT 'Menunggu'
            );

            CREATE TABLE IF NOT EXISTS prediksi (
                id_prediksi INTEGER PRIMARY KEY AUTOINCREMENT,
                id_laporan INTEGER NOT NULL,
                kategori TEXT NOT NULL,
                skor_energy REAL NOT NULL,
                prioritas TEXT NOT NULL,
                skor_urut INTEGER NOT NULL,
                status_ood TEXT NOT NULL,
                id_model INTEGER NOT NULL,
                waktu_prediksi TEXT NOT NULL,
                FOREIGN KEY (id_laporan) REFERENCES laporan(id_laporan) ON DELETE CASCADE,
                FOREIGN KEY (id_model) REFERENCES registri_model(id_model)
            );

            CREATE TABLE IF NOT EXISTS klaster_unknown (
                id_klaster INTEGER PRIMARY KEY AUTOINCREMENT,
                ringkasan TEXT NOT NULL,
                jumlah_laporan INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'Menunggu Tinjauan'
            );

            CREATE TABLE IF NOT EXISTS label_petugas (
                id_label INTEGER PRIMARY KEY AUTOINCREMENT,
                id_laporan INTEGER NOT NULL,
                id_petugas TEXT NOT NULL,
                label_final TEXT NOT NULL,
                tindakan TEXT NOT NULL,
                waktu TEXT NOT NULL,
                FOREIGN KEY (id_laporan) REFERENCES laporan(id_laporan) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS log_petugas (
                id_log INTEGER PRIMARY KEY AUTOINCREMENT,
                id_petugas TEXT NOT NULL,
                aksi TEXT NOT NULL,
                waktu TEXT NOT NULL
            );
            """
        )

        # Seed registri_model jika kosong
        cur = conn.execute("SELECT COUNT(*) FROM registri_model")
        if cur.fetchone()[0] == 0:
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(
                """
                INSERT INTO registri_model (nama, versi, metrik_validasi, ambang_energy, status_aktif, waktu_dibuat)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (
                    "XLM-RoBERTa + Energy OWML",
                    "v1.0-p82",
                    "Closed Acc 0.7667 | Macro F1 0.7586 | OWML AUROC 0.7731",
                    DEFAULT_ENERGY_THRESHOLD,
                    now_str,
                ),
            )

        # Seed laporan & prediksi awal jika kosong
        cur = conn.execute("SELECT COUNT(*) FROM laporan")
        if cur.fetchone()[0] == 0:
            id_model = conn.execute(
                "SELECT id_model FROM registri_model WHERE status_aktif = 1 LIMIT 1"
            ).fetchone()[0]

            for idx, item in enumerate(INITIAL_REPORTS, start=1):
                kode_tiket = f"SGP-{idx:04d}"
                cur_lap = conn.execute(
                    """
                    INSERT INTO laporan (kode_tiket, teks, lokasi_nama, lintang, bujur, waktu_masuk, kanal, status_tiket)
                    VALUES (?, ?, ?, ?, ?, ?, 'Simulasi Awal', ?)
                    """,
                    (
                        kode_tiket,
                        item["Isi Laporan"],
                        item["Lokasi"],
                        item["lat"],
                        item["lon"],
                        item["Waktu"],
                        "Diproses" if item["skor_urut"] == 1 else "Menunggu",
                    ),
                )
                id_lap = cur_lap.lastrowid
                conn.execute(
                    """
                    INSERT INTO prediksi (id_laporan, kategori, skor_energy, prioritas, skor_urut, status_ood, id_model, waktu_prediksi)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        id_lap,
                        item["Kategori"],
                        item["Skor Energy"],
                        item["Prioritas"],
                        item["skor_urut"],
                        item["Status"],
                        id_model,
                        item["Waktu"],
                    ),
                )

            _sync_unknown_cluster(conn)


def _sync_unknown_cluster(conn: sqlite3.Connection) -> None:
    """Menyinkronkan ringkasan tabel klaster_unknown dengan laporan berstatus Unknown."""
    rows = conn.execute(
        """
        SELECT l.teks
        FROM laporan l
        JOIN prediksi p ON p.id_laporan = l.id_laporan
        WHERE p.status_ood = 'Unknown'
        ORDER BY l.id_laporan DESC
        """
    ).fetchall()

    jumlah = len(rows)
    if jumlah == 0:
        ringkasan = "Tidak ada laporan berstatus Unknown yang menunggu peninjauan."
        status = "Selesai"
    else:
        contoh = rows[0]["teks"][:90]
        ringkasan = f"Contoh terbaru: {contoh}..." if len(rows[0]["teks"]) > 90 else f"Contoh terbaru: {contoh}"
        status = "Menunggu Tinjauan"

    existing = conn.execute("SELECT id_klaster FROM klaster_unknown LIMIT 1").fetchone()
    if existing:
        conn.execute(
            "UPDATE klaster_unknown SET ringkasan = ?, jumlah_laporan = ?, status = ? WHERE id_klaster = ?",
            (ringkasan, jumlah, status, existing["id_klaster"]),
        )
    else:
        conn.execute(
            "INSERT INTO klaster_unknown (ringkasan, jumlah_laporan, status) VALUES (?, ?, ?)",
            (ringkasan, jumlah, status),
        )


def reset_database(db_path: str = DEFAULT_DB_PATH) -> None:
    """Mengatur ulang isi database ke kondisi awal penelitian."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            DELETE FROM label_petugas;
            DELETE FROM log_petugas;
            DELETE FROM prediksi;
            DELETE FROM laporan;
            DELETE FROM klaster_unknown;
            DELETE FROM registri_model;
            DELETE FROM sqlite_sequence;
            """
        )
    init_database(db_path)


def get_active_model_record(db_path: str = DEFAULT_DB_PATH) -> Dict:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM registri_model WHERE status_aktif = 1 ORDER BY id_model DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else {}


def update_active_model_threshold(threshold: float, db_path: str = DEFAULT_DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE registri_model SET ambang_energy = ? WHERE status_aktif = 1",
            (float(threshold),),
        )


def insert_report_with_prediction(
    teks: str,
    lokasi_nama: str,
    lintang: float,
    bujur: float,
    kanal: str,
    pred: Dict,
    db_path: str = DEFAULT_DB_PATH,
) -> str:
    """Menyimpan laporan warga + prediksi model dan mengembalikan kode_tiket."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        id_model_row = conn.execute(
            "SELECT id_model FROM registri_model WHERE status_aktif = 1 ORDER BY id_model DESC LIMIT 1"
        ).fetchone()
        id_model = id_model_row["id_model"] if id_model_row else 1

        max_id_row = conn.execute("SELECT COALESCE(MAX(id_laporan), 0) AS m FROM laporan").fetchone()
        next_num = int(max_id_row["m"]) + 1
        kode_tiket = f"SGP-{next_num:04d}"

        cur_lap = conn.execute(
            """
            INSERT INTO laporan (kode_tiket, teks, lokasi_nama, lintang, bujur, waktu_masuk, kanal, status_tiket)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'Menunggu')
            """,
            (kode_tiket, teks, lokasi_nama, float(lintang), float(bujur), now_str, kanal),
        )
        id_laporan = cur_lap.lastrowid

        conn.execute(
            """
            INSERT INTO prediksi (id_laporan, kategori, skor_energy, prioritas, skor_urut, status_ood, id_model, waktu_prediksi)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                id_laporan,
                pred["kategori"],
                float(pred["energy"]),
                pred["prioritas"],
                int(pred["skor_urut"]),
                pred["status"],
                id_model,
                now_str,
            ),
        )
        _sync_unknown_cluster(conn)
    return kode_tiket


def fetch_joined_reports(db_path: str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Mengambil gabungan tabel laporan + prediksi untuk dashboard dan peta."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                l.id_laporan,
                l.kode_tiket AS "Tiket",
                p.prioritas AS "Prioritas",
                p.skor_urut AS "skor_urut",
                l.waktu_masuk AS "Waktu",
                l.lokasi_nama AS "Lokasi",
                l.lintang AS "lat",
                l.bujur AS "lon",
                l.teks AS "Isi Laporan",
                p.kategori AS "Kategori",
                p.skor_energy AS "Skor Energy",
                p.status_ood AS "Status",
                l.status_tiket AS "Status Tiket",
                l.kanal AS "Kanal"
            FROM laporan l
            JOIN prediksi p ON p.id_laporan = l.id_laporan
            ORDER BY p.skor_urut ASC, l.id_laporan DESC
            """
        ).fetchall()
    if not rows:
        return pd.DataFrame(
            columns=[
                "id_laporan",
                "Tiket",
                "Prioritas",
                "skor_urut",
                "Waktu",
                "Lokasi",
                "lat",
                "lon",
                "Isi Laporan",
                "Kategori",
                "Skor Energy",
                "Status",
                "Status Tiket",
                "Kanal",
            ]
        )
    return pd.DataFrame([dict(r) for r in rows])


def get_ticket_status(kode_tiket: str, db_path: str = DEFAULT_DB_PATH) -> Optional[Dict]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                l.kode_tiket, l.teks, l.lokasi_nama, l.waktu_masuk, l.status_tiket,
                p.kategori, p.skor_energy, p.prioritas, p.status_ood
            FROM laporan l
            JOIN prediksi p ON p.id_laporan = l.id_laporan
            WHERE UPPER(l.kode_tiket) = UPPER(?)
            """,
            (kode_tiket.strip(),),
        ).fetchone()
        return dict(row) if row else None


def label_unknown_cluster(
    nama_kelas_baru: str,
    tingkat_urgensi_baru: str,
    id_petugas: str,
    abaikan: bool = False,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """Memberi label kelas baru pada seluruh laporan Unknown atau mengabaikannya."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        unknown_rows = conn.execute(
            "SELECT id_laporan FROM prediksi WHERE status_ood = 'Unknown'"
        ).fetchall()
        if not unknown_rows:
            return 0

        if abaikan:
            kategori_baru = "Diabaikan Petugas (Non-Kedaruratan)"
            status_ood_baru = "Diabaikan"
            prioritas_baru = "🟢 RENDAH (Arsip)"
            skor_urut = 3
            tindakan = "Abaikan Klaster Unknown"
            status_tiket = "Selesai"
        else:
            kategori_baru = f"✅ {nama_kelas_baru.strip()} (Kelas Baru)"
            status_ood_baru = "Dikenali"
            prioritas_baru = tingkat_urgensi_baru
            skor_urut = 1 if "TINGGI" in tingkat_urgensi_baru else 2
            tindakan = "Pelabelan Kelas Baru OWML"
            status_tiket = "Diproses"

        for r in unknown_rows:
            id_lap = r["id_laporan"]
            conn.execute(
                """
                UPDATE prediksi
                SET kategori = ?, status_ood = ?, prioritas = ?, skor_urut = ?
                WHERE id_laporan = ?
                """,
                (kategori_baru, status_ood_baru, prioritas_baru, skor_urut, id_lap),
            )
            conn.execute(
                "UPDATE laporan SET status_tiket = ? WHERE id_laporan = ?",
                (status_tiket, id_lap),
            )
            conn.execute(
                """
                INSERT INTO label_petugas (id_laporan, id_petugas, label_final, tindakan, waktu)
                VALUES (?, ?, ?, ?, ?)
                """,
                (id_lap, id_petugas, kategori_baru, tindakan, now_str),
            )

        conn.execute(
            "INSERT INTO log_petugas (id_petugas, aksi, waktu) VALUES (?, ?, ?)",
            (
                id_petugas,
                f"{tindakan}: {len(unknown_rows)} laporan -> {kategori_baru}",
                now_str,
            ),
        )
        _sync_unknown_cluster(conn)
        return len(unknown_rows)


def update_single_report(
    id_laporan: int,
    label_baru: str,
    prioritas_baru: str,
    status_tiket_baru: str,
    id_petugas: str,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Memperbarui/mengoreksi kategori, prioritas, dan status tiket satu laporan."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    skor_urut = 1 if "TINGGI" in prioritas_baru else (2 if "SEDANG" in prioritas_baru else 3)

    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE prediksi
            SET kategori = ?, prioritas = ?, skor_urut = ?, status_ood = 'Dikenali'
            WHERE id_laporan = ?
            """,
            (label_baru, prioritas_baru, skor_urut, id_laporan),
        )
        conn.execute(
            "UPDATE laporan SET status_tiket = ? WHERE id_laporan = ?",
            (status_tiket_baru, id_laporan),
        )
        conn.execute(
            """
            INSERT INTO label_petugas (id_laporan, id_petugas, label_final, tindakan, waktu)
            VALUES (?, ?, ?, ?, ?)
            """,
            (id_laporan, id_petugas, label_baru, f"Koreksi/Update Tiket ({status_tiket_baru})", now_str),
        )
        conn.execute(
            "INSERT INTO log_petugas (id_petugas, aksi, waktu) VALUES (?, ?, ?)",
            (
                id_petugas,
                f"Update laporan #{id_laporan}: kategori='{label_baru}', tiket='{status_tiket_baru}'",
                now_str,
            ),
        )
        _sync_unknown_cluster(conn)


def fetch_table_df(table_name: str, db_path: str = DEFAULT_DB_PATH) -> pd.DataFrame:
    allowed = {
        "laporan",
        "prediksi",
        "klaster_unknown",
        "label_petugas",
        "log_petugas",
        "registri_model",
    }
    if table_name not in allowed:
        raise ValueError(f"Tabel tidak dikenal: {table_name}")
    with get_connection(db_path) as conn:
        return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
