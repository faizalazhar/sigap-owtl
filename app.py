"""
SIGAP-OWTL: Sistem Tanggap Darurat Bencana dan Prioritas Respons
Berbasis XLM-RoBERTa dan Open World Machine Learning (Energy-based OWML).
Disesuaikan dengan rancangan DFD, UI, Basis Data 6 Tabel, dan Evaluasi Penelitian.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_store import (
    APP_SUBTITLE,
    APP_TITLE,
    DEFAULT_ID2LABEL,
    EXAMPLE_REPORTS,
    LOKASI_LAMPUNG,
    PRIORITY_OPTIONS,
    RESEARCH_METRICS,
    TEAM_MEMBERS,
    TICKET_STATUS_OPTIONS,
)
from database import (
    fetch_joined_reports,
    fetch_table_df,
    get_active_model_record,
    get_ticket_status,
    init_database,
    insert_report_with_prediction,
    label_unknown_cluster,
    reset_database,
    update_active_model_threshold,
    update_single_report,
)
from model_engine import load_model_bundle, predict_texts

st.set_page_config(
    page_title="SIGAP-OWTL | Tanggap Darurat & Riset OWML",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Memuat model XLM-RoBERTa + konfigurasi OWML...")
def get_cached_bundle(model_dir: str):
    return load_model_bundle(model_dir)


def init_app_state():
    init_database()
    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None
    if "last_ticket" not in st.session_state:
        st.session_state.last_ticket = None
    if "draft_teks" not in st.session_state:
        st.session_state.draft_teks = ""
    if "draft_lokasi" not in st.session_state:
        st.session_state.draft_lokasi = list(LOKASI_LAMPUNG.keys())[0]


def build_map_figure(df: pd.DataFrame, zoom: int = 7, height: int = 400) -> go.Figure:
    fig = px.scatter_map(
        df,
        lat="lat",
        lon="lon",
        color="Prioritas",
        hover_name="Lokasi",
        hover_data=["Tiket", "Isi Laporan", "Kategori", "Skor Energy", "Status", "Status Tiket"],
        color_discrete_map={
            "🔴 TINGGI (Segera Tanggap)": "#EF4444",
            "🔴 TINGGI (Verifikasi Bahaya Baru)": "#8B5CF6",
            "🟡 SEDANG (Tindak Lanjut)": "#F59E0B",
            "🟢 RENDAH (Arsip)": "#10B981",
        },
        zoom=zoom,
        height=height,
    )
    fig.update_layout(
        map_style="open-street-map",
        margin=dict(r=0, t=0, l=0, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def build_location_preview_map(lat: float, lon: float, label: str) -> go.Figure:
    df_pt = pd.DataFrame([{"lat": lat, "lon": lon, "Lokasi": label}])
    fig = px.scatter_map(df_pt, lat="lat", lon="lon", hover_name="Lokasi", zoom=10, height=200)
    fig.update_traces(marker=dict(size=14, color="#DC2626"))
    fig.update_layout(map_style="open-street-map", margin=dict(r=0, t=0, l=0, b=0))
    return fig


def build_energy_gauge(energy: float, threshold: float) -> go.Figure:
    is_unknown = energy > threshold
    bar_color = "#8B5CF6" if is_unknown else "#10B981"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=energy,
            delta={
                "reference": threshold,
                "increasing": {"color": "#EF4444"},
                "decreasing": {"color": "#10B981"},
            },
            title={"text": f"Free Energy Score (Ambang Batas: {threshold:.4f})"},
            gauge={
                "axis": {"range": [-8.0, 0.0]},
                "bar": {"color": bar_color},
                "threshold": {
                    "line": {"color": "#EF4444", "width": 4},
                    "thickness": 0.8,
                    "value": threshold,
                },
                "steps": [
                    {"range": [-8.0, threshold], "color": "rgba(16, 185, 129, 0.15)"},
                    {"range": [threshold, 0.0], "color": "rgba(239, 68, 68, 0.15)"},
                ],
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=45, b=10))
    return fig


def main():
    init_app_state()

    # ==========================================
    # SIDEBAR: KESEHATAN MODEL, PARAMETER OWML & IDENTITAS PETUGAS
    # ==========================================
    with st.sidebar:
        st.header("⚙️ Kesehatan & Konfigurasi Model")
        model_dir = st.text_input("Direktori Model", value="./model_sigap_final")
        bundle = get_cached_bundle(model_dir)
        active_model_rec = get_active_model_record()

        if bundle.mode == "model":
            st.success("🟢 Model Aktif: `xlm-roberta-base`")
        else:
            st.warning("🟡 Mode Simulasi UI Aktif")
            if bundle.error_message:
                st.caption(bundle.error_message)

        if active_model_rec:
            st.caption(
                f"**Registri Model:** {active_model_rec.get('nama')} (`{active_model_rec.get('versi')}`)\n\n"
                f"**Validasi:** {active_model_rec.get('metrik_validasi')}"
            )

        st.divider()
        st.subheader("Kalibrasi Energy OWML")
        threshold_val = st.slider(
            "Ambang Energy (Threshold)",
            min_value=-7.0,
            max_value=-1.0,
            value=float(bundle.energy_threshold),
            step=0.05,
            help="Skor Energy > Ambang diklasifikasikan sebagai UNKNOWN_NEW_CLASS. "
            "Ambang kalibrasi akhir pada prototipe: -3.854 (-3.8539).",
        )
        if st.button("💾 Simpan Ambang ke Registri Model", use_container_width=True):
            update_active_model_threshold(threshold_val)
            st.toast(f"Ambang energy diperbarui ke {threshold_val:.4f} di registri_model.")

        temperature_val = st.slider(
            "Temperature (T)",
            min_value=0.5,
            max_value=3.0,
            value=1.0,
            step=0.1,
            help="Skala Free Energy: E(x) = -T * logsumexp(logits / T).",
        )

        st.divider()
        st.subheader("👮 Sesi Petugas")
        id_petugas = st.selectbox(
            "Identitas Petugas Aktif",
            options=["BPBD-Lampung-01", "Basarnas-Lampung-02", "Admin-Riset-OWTL"],
            help="Digunakan untuk mencatat audit pada tabel label_petugas dan log_petugas.",
        )

        st.divider()
        if st.button("🔄 Reset Basis Data (sigap_owtl.db)", use_container_width=True):
            reset_database()
            st.session_state.last_prediction = None
            st.session_state.last_ticket = None
            st.rerun()

        st.divider()
        with st.expander("👥 Tim Peneliti SIGAP-OWTL"):
            for m in TEAM_MEMBERS:
                st.caption(f"• {m['nama']} — `{m['nim']}`")

    # ==========================================
    # HEADER UTAMA
    # ==========================================
    st.title(f"🚨 {APP_TITLE}: Tanggap Darurat Bencana & Prioritas Respons")
    st.caption(APP_SUBTITLE)

    tab_warga, tab_petugas, tab_riset = st.tabs(
        [
            "📱 Lapor Kejadian (Warga)",
            "🖥️ Dashboard Petugas (BPBD / Basarnas)",
            "🔬 Evaluasi & Riset Model (OWTL Lab)",
        ]
    )

    # ==========================================
    # TAB 1: LAPOR KEJADIAN (WARGA) + PELACAKAN TIKET
    # ==========================================
    with tab_warga:
        st.markdown(
            "Ceritakan apa yang terjadi. Sistem otomatis mendeteksi kategori, skor Energy OWML, "
            "prioritas penanganan, dan menerbitkan **nomor tiket** untuk pelacakan status."
        )

        st.markdown("**Uji Cepat Contoh Laporan:**")
        ex_cols = st.columns(len(EXAMPLE_REPORTS))
        for idx, ex in enumerate(EXAMPLE_REPORTS):
            if ex_cols[idx].button(ex["label"], key=f"ex_{idx}", use_container_width=True):
                st.session_state.draft_teks = ex["teks"]
                st.session_state.draft_lokasi = ex["lokasi"]
                st.rerun()

        col_form, col_result = st.columns([1.1, 1.0], gap="large")

        with col_form:
            with st.form("form_lapor_warga"):
                teks_input = st.text_area(
                    "Isi Laporan Kejadian",
                    value=st.session_state.draft_teks,
                    height=130,
                    placeholder="Contoh: Banjir setinggi dada di Way Halim, ada 3 lansia terjebak, butuh perahu karet.",
                )

                lokasi_options = list(LOKASI_LAMPUNG.keys()) + ["📍 Titik Koordinat Manual (GPS)"]
                default_loc_idx = (
                    lokasi_options.index(st.session_state.draft_lokasi)
                    if st.session_state.draft_lokasi in lokasi_options
                    else 0
                )
                lokasi_pilihan = st.selectbox("Lokasi Kejadian", options=lokasi_options, index=default_loc_idx)

                if lokasi_pilihan == "📍 Titik Koordinat Manual (GPS)":
                    c_lat, c_lon, c_nama = st.columns([1, 1, 1.4])
                    lat_val = c_lat.number_input("Lintang (Lat)", value=-5.3971, format="%.4f")
                    lon_val = c_lon.number_input("Bujur (Lon)", value=105.2668, format="%.4f")
                    lokasi_nama_final = c_nama.text_input("Nama Area", value="Bandar Lampung (GPS)")
                else:
                    lat_val, lon_val = LOKASI_LAMPUNG[lokasi_pilihan]
                    lokasi_nama_final = lokasi_pilihan

                submitted = st.form_submit_button("🚀 Kirim Laporan", type="primary", use_container_width=True)

            st.caption("Pratinjau Titik Lokasi Terpilih:")
            st.plotly_chart(build_location_preview_map(lat_val, lon_val, lokasi_nama_final), use_container_width=True)

            if submitted:
                if not teks_input.strip():
                    st.error("⚠️ Isi laporan tidak boleh kosong.")
                else:
                    st.session_state.draft_teks = teks_input
                    st.session_state.draft_lokasi = lokasi_pilihan
                    pred = predict_texts(
                        [teks_input.strip()],
                        bundle=bundle,
                        threshold_override=threshold_val,
                        temperature=temperature_val,
                    )[0]
                    kode_tiket = insert_report_with_prediction(
                        teks=teks_input.strip(),
                        lokasi_nama=lokasi_nama_final,
                        lintang=lat_val,
                        bujur=lon_val,
                        kanal="Web Warga",
                        pred=pred,
                    )
                    st.session_state.last_prediction = pred
                    st.session_state.last_ticket = kode_tiket

        with col_result:
            pred = st.session_state.last_prediction
            if pred is None:
                st.info("👈 Isi laporan atau pilih salah satu **Uji Cepat** untuk melihat hasil klasifikasi & nomor tiket.")
            else:
                if st.session_state.last_ticket:
                    st.info(f"🎫 **Nomor Tiket Laporan:** `{st.session_state.last_ticket}` (simpan untuk melacak status)")

                if pred["is_unknown"]:
                    st.warning(
                        "⚠️ **UNKNOWN (Kategori Baru / OOD Terdeteksi)**\n\n"
                        "Skor Energy melewati ambang batas. Sistem tidak memaksakan kategori lama "
                        "dan memasukkan laporan ke daftar **PRIORITAS TINGGI (Verifikasi Bahaya Baru)**."
                    )
                else:
                    st.success(f"✅ **Kategori Terdeteksi:** `{pred['kategori']}`")

                m1, m2 = st.columns(2)
                m1.metric("Tingkat Prioritas Tanggapan", pred["prioritas"])
                m2.metric(
                    "Skor Energy",
                    f"{pred['energy']:.4f}",
                    delta=f"{pred['margin']:+.4f} vs batas",
                    delta_color="inverse",
                )

                st.plotly_chart(build_energy_gauge(pred["energy"], pred["threshold"]), use_container_width=True)

                with st.expander("📊 Probabilitas Softmax pada 8 Kelas Dikenal"):
                    prob_df = pd.DataFrame(
                        [{"Kelas": k, "Probabilitas": v} for k, v in pred["probs"].items()]
                    ).sort_values("Probabilitas", ascending=True)
                    fig_prob = px.bar(prob_df, x="Probabilitas", y="Kelas", orientation="h", height=250, text_auto=".1%")
                    fig_prob.update_layout(margin=dict(l=0, r=10, t=10, b=0), xaxis_range=[0, 1])
                    st.plotly_chart(fig_prob, use_container_width=True)

        st.divider()
        with st.expander("🔎 Lacak Status Tiket Laporan Warga", expanded=False):
            c_trk1, c_trk2 = st.columns([2, 1])
            kode_cari = c_trk1.text_input(
                "Masukkan Nomor Tiket",
                value=st.session_state.last_ticket or "SGP-0001",
                placeholder="Contoh: SGP-0001",
            )
            if c_trk2.button("Cek Status Tiket", use_container_width=True):
                hasil_tiket = get_ticket_status(kode_cari)
                if not hasil_tiket:
                    st.error(f"Tiket `{kode_cari}` tidak ditemukan.")
                else:
                    st.success(
                        f"**Tiket:** `{hasil_tiket['kode_tiket']}` | "
                        f"**Status Penanganan:** `{hasil_tiket['status_tiket']}` | "
                        f"**Prioritas:** {hasil_tiket['prioritas']}"
                    )
                    st.write(
                        f"**Kategori:** `{hasil_tiket['kategori']}` "
                        f"(Energy: `{hasil_tiket['skor_energy']:.3f}`) — **Lokasi:** {hasil_tiket['lokasi_nama']}"
                    )
                    st.caption(f"Isi laporan: {hasil_tiket['teks']}")

    # ==========================================
    # TAB 2: DASHBOARD PETUGAS (BPBD / BASARNAS)
    # ==========================================
    with tab_petugas:
        df_all = fetch_joined_reports()

        total_lap = len(df_all)
        jml_tinggi = int((df_all["skor_urut"] == 1).sum()) if not df_all.empty else 0
        jml_unknown = int((df_all["Status"] == "Unknown").sum()) if not df_all.empty else 0
        jml_sedang = int((df_all["skor_urut"] == 2).sum()) if not df_all.empty else 0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Laporan Masuk", total_lap)
        k2.metric("🔴 Prioritas Tinggi (Segera)", jml_tinggi)
        k3.metric("🟣 Klaster Unknown (OWML)", jml_unknown)
        k4.metric("🟡 Prioritas Sedang", jml_sedang)

        st.divider()
        st.subheader("🚨 Tabel Antrean Prioritas Tinggi (Wajib Segera Ditanggapi)")
        if df_all.empty:
            st.info("Belum ada laporan.")
        else:
            df_segera = df_all[df_all["skor_urut"] == 1][
                ["Tiket", "Prioritas", "Waktu", "Lokasi", "Isi Laporan", "Kategori", "Skor Energy", "Status", "Status Tiket"]
            ]
            st.dataframe(df_segera, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("📋 Seluruh Laporan Masuk & Peta Sebaran Prioritas")
        filter_pilihan = st.radio(
            "Filter Tampilan Laporan",
            options=[
                "Semua",
                "Dikenali",
                f"Unknown ({jml_unknown})",
                "🔴 Prioritas Tinggi (Segera Tanggap)",
                "🟡 Prioritas Sedang",
            ],
            horizontal=True,
        )

        df_filtered = df_all.copy()
        if filter_pilihan == "Dikenali":
            df_filtered = df_filtered[df_filtered["Status"] == "Dikenali"]
        elif filter_pilihan.startswith("Unknown"):
            df_filtered = df_filtered[df_filtered["Status"] == "Unknown"]
        elif filter_pilihan == "🔴 Prioritas Tinggi (Segera Tanggap)":
            df_filtered = df_filtered[df_filtered["skor_urut"] == 1]
        elif filter_pilihan == "🟡 Prioritas Sedang":
            df_filtered = df_filtered[df_filtered["skor_urut"] == 2]

        col_map, col_right = st.columns([1.0, 1.15], gap="medium")
        with col_map:
            if df_filtered.empty:
                st.info("Tidak ada laporan pada filter ini.")
            else:
                st.plotly_chart(build_map_figure(df_filtered), use_container_width=True)
            st.caption("Legenda Prioritas: 🔴 Merah = Mendesak/Segera | 🟣 Ungu = Unknown (Verifikasi Baru) | 🟡 Kuning = Sedang | 🟢 Hijau = Rendah")

        with col_right:
            st.dataframe(
                df_filtered[
                    ["Tiket", "Prioritas", "Waktu", "Lokasi", "Isi Laporan", "Kategori", "Skor Energy", "Status", "Status Tiket"]
                ],
                use_container_width=True,
                hide_index=True,
                height=240,
            )

            # Panel Klaster Unknown (sesuai rancangan Slide 12)
            klaster_df = fetch_table_df("klaster_unknown")
            ringkasan_klaster = klaster_df.iloc[0]["ringkasan"] if not klaster_df.empty else "-"
            with st.container(border=True):
                st.markdown(f"**🧩 Klaster Unknown: {jml_unknown} laporan**")
                st.caption(ringkasan_klaster)
                if jml_unknown > 0:
                    c_in1, c_in2 = st.columns(2)
                    nama_kelas_baru = c_in1.text_input(
                        "Nama kelas baru",
                        placeholder="misal: semburan_lumpur",
                    )
                    tingkat_urgensi_baru = c_in2.selectbox(
                        "Tetapkan prioritas",
                        options=["🔴 TINGGI (Segera Tanggap)", "🟡 SEDANG (Tindak Lanjut)"],
                    )
                    b_lbl, b_ign = st.columns(2)
                    if b_lbl.button("✅ Beri label kelas baru", type="primary", use_container_width=True):
                        if not nama_kelas_baru.strip():
                            st.warning("Isi nama kelas baru terlebih dahulu.")
                        else:
                            n = label_unknown_cluster(nama_kelas_baru, tingkat_urgensi_baru, id_petugas, abaikan=False)
                            st.success(f"{n} laporan Unknown diberi label `{nama_kelas_baru.strip()}`.")
                            st.rerun()
                    if b_ign.button("🚫 Abaikan", use_container_width=True):
                        n = label_unknown_cluster("", "", id_petugas, abaikan=True)
                        st.info(f"{n} laporan Unknown diarsipkan/diabaikan.")
                        st.rerun()

        st.divider()
        with st.expander("✏️ Koreksi Kategori & Penugasan Status Tiket (Per Laporan)", expanded=False):
            if df_all.empty:
                st.caption("Tidak ada laporan.")
            else:
                opsi_laporan = {
                    f"{row['Tiket']} — {row['Lokasi']} ({row['Kategori']})": row
                    for _, row in df_all.iterrows()
                }
                pilihan_lap = st.selectbox("Pilih Laporan", options=list(opsi_laporan.keys()))
                row_sel = opsi_laporan[pilihan_lap]
                st.caption(f"**Isi Laporan:** {row_sel['Isi Laporan']}")

                c1, c2, c3 = st.columns(3)
                daftar_kategori = list(DEFAULT_ID2LABEL.values()) + [str(row_sel["Kategori"])]
                daftar_kategori = list(dict.fromkeys(daftar_kategori))
                kat_koreksi = c1.selectbox(
                    "Koreksi / Tetapkan Kategori",
                    options=daftar_kategori,
                    index=daftar_kategori.index(str(row_sel["Kategori"])),
                )
                prio_koreksi = c2.selectbox(
                    "Prioritas",
                    options=PRIORITY_OPTIONS,
                    index=PRIORITY_OPTIONS.index(row_sel["Prioritas"]) if row_sel["Prioritas"] in PRIORITY_OPTIONS else 0,
                )
                tiket_koreksi = c3.selectbox(
                    "Status Tiket",
                    options=TICKET_STATUS_OPTIONS,
                    index=TICKET_STATUS_OPTIONS.index(row_sel["Status Tiket"])
                    if row_sel["Status Tiket"] in TICKET_STATUS_OPTIONS
                    else 0,
                )
                if st.button("💾 Simpan Koreksi & Catat ke Log Petugas", type="primary"):
                    update_single_report(
                        id_laporan=int(row_sel["id_laporan"]),
                        label_baru=kat_koreksi,
                        prioritas_baru=prio_koreksi,
                        status_tiket_baru=tiket_koreksi,
                        id_petugas=id_petugas,
                    )
                    st.success(f"Perubahan pada `{row_sel['Tiket']}` tersimpan ke label_petugas & log_petugas.")
                    st.rerun()

        with st.expander("🗄️ Audit Basis Data (6 Tabel Rancangan Slide 13) & Ekspor Retraining", expanded=False):
            tbl_choice = st.selectbox(
                "Tampilkan Tabel Basis Data",
                options=["laporan", "prediksi", "klaster_unknown", "label_petugas", "log_petugas", "registri_model"],
            )
            st.dataframe(fetch_table_df(tbl_choice), use_container_width=True, hide_index=True)

            csv_retrain = df_all.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Ekspor Data Laporan & Label Petugas (CSV) untuk Proses 5: Pelatihan Ulang Model",
                data=csv_retrain,
                file_name="sigap_owtl_retraining_export.csv",
                mime="text/csv",
                use_container_width=True,
            )

    # ==========================================
    # TAB 3: EVALUASI & RISET MODEL (OWTL LAB)
    # ==========================================
    with tab_riset:
        st.subheader("📊 Ringkasan Eksperimen Penelitian SIGAP-OWTL")
        d_info = RESEARCH_METRICS["dataset_info"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Backbone Terbaik", "XLM-RoBERTa")
        m2.metric("Closed-Set Accuracy / F1", "76.67% / 75.86%")
        m3.metric("OWML Terbaik (Energy AUROC)", "0.7731")
        m4.metric("Dataset Bersih HumAID", f"{d_info['total_bersih']:,} Data")

        st.info(
            f"**Skema Open-Set (Slide 3):** {d_info['sumber']} -> **8 kelas dikenal** dan "
            f"**2 kelas unknown** ({', '.join(d_info['unknown_classes'])}). "
            f"Panjang teks: {d_info['panjang_kata']}."
        )

        col_s1, col_s2 = st.columns(2, gap="large")
        with col_s1:
            st.markdown("**Tahap 1 — Perbandingan 3 Model Transformer (`closed_test`: 1.440 data, Slide 5)**")
            df_s1 = pd.DataFrame(RESEARCH_METRICS["stage1_backbone"])
            st.dataframe(df_s1, use_container_width=True, hide_index=True)
            df_s1_melt = df_s1.melt(id_vars="Model", value_vars=["Closed Accuracy", "Closed Macro F1"], var_name="Metrik", value_name="Nilai")
            fig_s1 = px.bar(df_s1_melt, x="Model", y="Nilai", color="Metrik", barmode="group", text_auto=".4f", height=270)
            fig_s1.update_layout(yaxis_range=[0.7, 0.8], margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_s1, use_container_width=True)

        with col_s2:
            st.markdown("**Tahap 2 — Perbandingan 9 Kombinasi Model × Metode OWML (`open_world_test`: 2.890 data, Slide 8)**")
            df_s2 = pd.DataFrame(RESEARCH_METRICS["stage2_owml"])
            st.dataframe(df_s2, use_container_width=True, hide_index=True, height=380)

        st.divider()
        c_comp, c_cls = st.columns([1.0, 1.2], gap="large")
        with c_comp:
            st.markdown("**Kalibrasi Ambang Batas Notebook (`Salinan_dari_Fix (2).ipynb`)**")
            st.dataframe(pd.DataFrame(RESEARCH_METRICS["threshold_comparison"]), use_container_width=True, hide_index=True)
            st.caption(
                f"Catatan: Pada run notebook tercatat AUROC Energy `{RESEARCH_METRICS['notebook_auroc']:.4f}` "
                "dengan ambang akhir persentil-82 (`-3.8539`), sedangkan tabel benchmark utama pada Slide 8 "
                "mencatat AUROC terbaik `0.7731` dan AUPR `0.7596`."
            )
            split_df = pd.DataFrame(
                [{"Split": k, "Jumlah": v} for k, v in RESEARCH_METRICS["dataset_splits"].items()]
            )
            fig_split = px.bar(split_df, x="Split", y="Jumlah", text_auto=True, height=230, title="Pembagian Dataset Eksperimen")
            fig_split.update_layout(margin=dict(l=0, r=0, t=35, b=0))
            st.plotly_chart(fig_split, use_container_width=True)

        with c_cls:
            st.markdown("**Laporan Klasifikasi per Kelas (Ambang Persentil 82: `-3.8539`)**")
            st.dataframe(pd.DataFrame(RESEARCH_METRICS["per_class_final"]), use_container_width=True, hide_index=True, height=370)

        st.divider()
        st.subheader("🧪 Uji Batch CSV (Evaluasi Distribusi Energy Score)")
        uploaded_csv = st.file_uploader("Unggah file CSV (mis. sampel `humaid_selected_cols.csv`)", type=["csv"])
        if uploaded_csv is not None:
            df_up = pd.read_csv(uploaded_csv)
            text_cols = [c for c in df_up.columns if df_up[c].dtype == "object"]
            if not text_cols:
                st.error("Tidak ditemukan kolom teks bertipe string pada CSV.")
            else:
                default_col = "teks_bersih_en" if "teks_bersih_en" in text_cols else text_cols[0]
                col_teks = st.selectbox("Pilih kolom teks", options=text_cols, index=text_cols.index(default_col))
                max_rows = st.slider("Maksimum baris uji", min_value=10, max_value=min(500, len(df_up)), value=min(100, len(df_up)))

                if st.button("▶️ Jalankan Inferensi Batch", type="primary"):
                    sample_df = df_up.dropna(subset=[col_teks]).head(max_rows).copy()
                    preds = predict_texts(
                        sample_df[col_teks].astype(str).tolist(),
                        bundle=bundle,
                        threshold_override=threshold_val,
                        temperature=temperature_val,
                    )
                    res_df = pd.DataFrame(preds)[["text", "kategori", "energy", "threshold", "prioritas", "status"]]
                    st.dataframe(res_df, use_container_width=True, hide_index=True, height=280)

                    fig_hist = px.histogram(
                        res_df,
                        x="energy",
                        color="status",
                        nbins=30,
                        title="Distribusi Free Energy Score pada Batch Uji",
                    )
                    fig_hist.add_vline(
                        x=threshold_val,
                        line_dash="dash",
                        line_color="red",
                        annotation_text=f"Batas ({threshold_val:.3f})",
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)

                    st.download_button(
                        "⬇️ Unduh Hasil Uji Batch (CSV)",
                        data=res_df.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_uji_batch_owtl.csv",
                        mime="text/csv",
                    )


if __name__ == "__main__":
    main()
