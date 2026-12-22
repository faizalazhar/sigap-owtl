"""
Portal Tipe 2: Dashboard Operasional BPBD & Basarnas.
Lengkap namun ringkas dan padat untuk pemantauan real-time, triase prioritas,
validasi Klaster Unknown (OWML), dan penugasan status tiket.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_store import DEFAULT_ID2LABEL, PRIORITY_OPTIONS, TICKET_STATUS_OPTIONS
from database import (
    fetch_joined_reports,
    fetch_table_df,
    label_unknown_cluster,
    update_single_report,
)
from styles import render_raw_html


def _build_ops_map(df: pd.DataFrame) -> go.Figure:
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
        zoom=7,
        height=355,
    )
    fig.update_layout(
        map_style="open-street-map",
        margin=dict(r=0, t=0, l=0, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def render_petugas_dashboard(id_petugas: str, active_model_rec: dict) -> None:
    """Merender dashboard pemantauan ringkas & padat untuk BPBD & Basarnas."""
    versi_model = active_model_rec.get("versi", "v1.0-p82")
    ambang = active_model_rec.get("ambang_energy", -3.8539)

    render_raw_html(
        f"""
        <div class="ops-banner">
            <div>
                <h2>🛰️ Command Center BPBD &amp; Basarnas — SIGAP-OWTL</h2>
                <div style="font-size:0.82rem;color:#CBD5E1;">
                    Petugas Aktif: <strong>{id_petugas}</strong> &nbsp;|&nbsp;
                    Model: <code>{versi_model}</code> (Ambang Energy: <code>{ambang:.4f}</code>)
                </div>
            </div>
            <span class="ops-badge">LIVE MONITORING</span>
        </div>
        """
    )

    df_all = fetch_joined_reports()

    # Baris 1: 4 KPI Ringkas + Tombol Segarkan
    total_lap = len(df_all)
    jml_tinggi = int((df_all["skor_urut"] == 1).sum()) if not df_all.empty else 0
    jml_unknown = int((df_all["Status"] == "Unknown").sum()) if not df_all.empty else 0
    jml_menunggu = int((df_all["Status Tiket"] == "Menunggu").sum()) if not df_all.empty else 0

    k1, k2, k3, k4, k5 = st.columns([1, 1, 1, 1, 0.7])
    k1.metric("Total Laporan", total_lap)
    k2.metric("🔴 Segera Tanggap", jml_tinggi)
    k3.metric("🟣 Unknown (OWML)", jml_unknown)
    k4.metric("⏳ Belum Ditangani", jml_menunggu)
    if k5.button("🔄 Segarkan", use_container_width=True):
        st.rerun()

    # Baris 2: Filter Padat
    f1, f2 = st.columns([2.2, 1.0])
    filter_kat = f1.radio(
        "Filter Prioritas / OOD",
        options=["Semua", "🔴 Segera Tanggap", f"🟣 Unknown ({jml_unknown})", "🟡 Sedang", "Dikenali"],
        horizontal=True,
        label_visibility="collapsed",
    )
    filter_tiket = f2.selectbox(
        "Filter Status Tiket",
        options=["Semua Status"] + TICKET_STATUS_OPTIONS,
        label_visibility="collapsed",
    )

    df_view = df_all.copy()
    if filter_kat == "🔴 Segera Tanggap":
        df_view = df_view[df_view["skor_urut"] == 1]
    elif filter_kat.startswith("🟣 Unknown"):
        df_view = df_view[df_view["Status"] == "Unknown"]
    elif filter_kat == "🟡 Sedang":
        df_view = df_view[df_view["skor_urut"] == 2]
    elif filter_kat == "Dikenali":
        df_view = df_view[df_view["Status"] == "Dikenali"]

    if filter_tiket != "Semua Status":
        df_view = df_view[df_view["Status Tiket"] == filter_tiket]

    # Baris 3: Grid 2 Kolom Padat (Kiri: Peta + Antrean Kritis | Kanan: Daftar Laporan + Aksi Cepat)
    col_left, col_right = st.columns([1.0, 1.2], gap="medium")

    with col_left:
        st.markdown("**🗺️ Peta Sebaran Kejadian & Prioritas**")
        if df_view.empty:
            st.info("Tidak ada titik kejadian sesuai filter.")
        else:
            st.plotly_chart(_build_ops_map(df_view), use_container_width=True)

        st.markdown("**🚨 Antrean Wajib Segera Ditanggapi (Prioritas Tinggi)**")
        df_segera = df_all[df_all["skor_urut"] == 1][
            ["Tiket", "Waktu", "Lokasi", "Kategori", "Status Tiket", "Isi Laporan"]
        ]
        st.dataframe(df_segera, use_container_width=True, hide_index=True, height=200)

    with col_right:
        st.markdown("**📋 Monitoring Seluruh Laporan Masuk**")
        st.dataframe(
            df_view[
                ["Tiket", "Prioritas", "Lokasi", "Kategori", "Skor Energy", "Status", "Status Tiket", "Isi Laporan"]
            ],
            use_container_width=True,
            hide_index=True,
            height=225,
        )

        # Panel Klaster Unknown (OWML)
        klaster_df = fetch_table_df("klaster_unknown")
        ringkasan_klaster = klaster_df.iloc[0]["ringkasan"] if not klaster_df.empty else "-"
        with st.container(border=True):
            st.markdown(f"**🧩 Klaster Unknown (OWML): `{jml_unknown}` laporan menunggu verifikasi**")
            st.caption(ringkasan_klaster)
            if jml_unknown > 0:
                c_u1, c_u2 = st.columns(2)
                nama_kelas_baru = c_u1.text_input("Nama kelas baru", placeholder="misal: semburan_lumpur", key="ops_new_cls")
                urgensi_baru = c_u2.selectbox(
                    "Prioritas kelas",
                    options=["🔴 TINGGI (Segera Tanggap)", "🟡 SEDANG (Tindak Lanjut)"],
                    key="ops_new_prio",
                )
                b_lbl, b_ign = st.columns(2)
                if b_lbl.button("✅ Beri label kelas baru", type="primary", use_container_width=True):
                    if not nama_kelas_baru.strip():
                        st.warning("Isi nama kelas baru terlebih dahulu.")
                    else:
                        n = label_unknown_cluster(nama_kelas_baru, urgensi_baru, id_petugas, abaikan=False)
                        st.success(f"{n} laporan Unknown dilabeli `{nama_kelas_baru.strip()}`.")
                        st.rerun()
                if b_ign.button("🚫 Abaikan Klaster", use_container_width=True):
                    label_unknown_cluster("", "", id_petugas, abaikan=True)
                    st.rerun()

        # Panel Aksi Cepat Tiket & Koreksi Kategori
        with st.container(border=True):
            st.markdown("**⚡ Aksi Cepat Penugasan Tiket & Koreksi Kategori**")
            if df_all.empty:
                st.caption("Belum ada laporan.")
            else:
                opsi_lap = {
                    f"{r['Tiket']} | {r['Lokasi']} | {r['Status Tiket']}": r
                    for _, r in df_all.iterrows()
                }
                sel_key = st.selectbox("Pilih Tiket", options=list(opsi_lap.keys()), label_visibility="collapsed")
                sel = opsi_lap[sel_key]

                a1, a2, a3, a4 = st.columns([1.3, 1.2, 0.9, 0.8])
                daftar_kat = list(dict.fromkeys(list(DEFAULT_ID2LABEL.values()) + [str(sel["Kategori"])]))
                kat_baru = a1.selectbox("Kategori", options=daftar_kat, index=daftar_kat.index(str(sel["Kategori"])), key="ops_kat")
                prio_baru = a2.selectbox(
                    "Prioritas",
                    options=PRIORITY_OPTIONS,
                    index=PRIORITY_OPTIONS.index(sel["Prioritas"]) if sel["Prioritas"] in PRIORITY_OPTIONS else 0,
                    key="ops_prio",
                )
                tiket_baru = a3.selectbox(
                    "Status",
                    options=TICKET_STATUS_OPTIONS,
                    index=TICKET_STATUS_OPTIONS.index(sel["Status Tiket"]) if sel["Status Tiket"] in TICKET_STATUS_OPTIONS else 0,
                    key="ops_stat",
                )
                a4.write("")
                if a4.button("Simpan", type="primary", use_container_width=True, key="ops_save"):
                    update_single_report(
                        id_laporan=int(sel["id_laporan"]),
                        label_baru=kat_baru,
                        prioritas_baru=prio_baru,
                        status_tiket_baru=tiket_baru,
                        id_petugas=id_petugas,
                    )
                    st.toast(f"{sel['Tiket']} diperbarui.")
                    st.rerun()

    # Baris 4: Audit Log & Ekspor Ringkas
    with st.expander("📜 Log Aktivitas Petugas & Ekspor Laporan", expanded=False):
        c_log1, c_log2 = st.columns([1.5, 1])
        with c_log1:
            st.dataframe(fetch_table_df("log_petugas").sort_values("id_log", ascending=False), use_container_width=True, hide_index=True, height=180)
        with c_log2:
            st.download_button(
                "⬇️ Unduh Rekap Laporan (CSV)",
                data=df_all.to_csv(index=False).encode("utf-8"),
                file_name="bpbd_basarnas_rekap_laporan.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.dataframe(fetch_table_df("label_petugas").sort_values("id_label", ascending=False), use_container_width=True, hide_index=True, height=130)
