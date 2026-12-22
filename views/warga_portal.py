"""
Portal Tipe 3: Masyarakat Umum (Responsive PWA Mobile-First).
Diutamakan kecepatan lapor, isian sederhana, dan pengalaman pengguna yang jelas.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from data_store import LOKASI_LAMPUNG
from database import get_ticket_status, insert_report_with_prediction
from model_engine import predict_texts

QUICK_CHIPS = [
    ("🌊 Banjir / Evakuasi", "Air banjir mulai masuk pemukiman warga, beberapa lansia dan anak-anak butuh evakuasi segera."),
    ("🌉 Jalan / Jembatan Putus", "Akses jalan dan jembatan penghubung terputus akibat longsor/banjir, kendaraan tidak bisa melintas."),
    ("🚑 Ada Korban Luka", "Ada warga yang terluka dan membutuhkan pertolongan medis serta ambulans segera di lokasi."),
    ("📦 Butuh Bantuan Logistik", "Warga di posko pengungsian membutuhkan bantuan makanan siap saji, air bersih, dan selimut."),
    ("⚠️ Bahaya Baru / Tak Biasa", "Muncul retakan tanah disertai semburan lumpur panas dan bau gas menyengat setelah gempa."),
]


def _render_mini_map(lat: float, lon: float, label: str):
    df_pt = pd.DataFrame([{"lat": lat, "lon": lon, "Lokasi": label}])
    fig = px.scatter_map(df_pt, lat="lat", lon="lon", hover_name="Lokasi", zoom=11, height=175)
    fig.update_traces(marker=dict(size=14, color="#DC2626"))
    fig.update_layout(map_style="open-street-map", margin=dict(r=0, t=0, l=0, b=0))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_warga_portal(bundle, threshold_val: float, switch_role_cb) -> None:
    """Merender portal laporan warga yang ringkas, cepat, dan ramah mobile/PWA."""
    st.markdown(
        """
        <div class="warga-hero">
            <h1>🚨 Lapor Cepat Bencana (SIGAP-OWTL)</h1>
            <p>Laporkan kejadian darurat di sekitar Anda dalam hitungan detik. Laporan langsung diteruskan ke BPBD &amp; Basarnas.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "warga_draft_teks" not in st.session_state:
        st.session_state.warga_draft_teks = ""
    if "warga_last_result" not in st.session_state:
        st.session_state.warga_last_result = None

    # 1. Tombol Cepat 1-Ketuk (mempercepat pelaporan di ponsel)
    st.caption("⚡ **Pilih cepat kondisi (opsional):**")
    chip_cols = st.columns(2)
    for idx, (chip_label, chip_text) in enumerate(QUICK_CHIPS):
        col = chip_cols[idx % 2]
        if col.button(chip_label, key=f"warga_chip_{idx}", use_container_width=True):
            st.session_state.warga_draft_teks = chip_text
            st.rerun()

    # 2. Formulir Utama Super Sederhana
    with st.form("form_warga_cepat", border=True):
        teks_laporan = st.text_area(
            "1. Apa yang terjadi?",
            value=st.session_state.warga_draft_teks,
            height=110,
            placeholder="Tulis singkat kejadian & kebutuhan mendesak (misal: Banjir setinggi dada di Way Halim, butuh perahu karet).",
        )

        lokasi_opsi = list(LOKASI_LAMPUNG.keys()) + ["📍 Input Titik Koordinat Manual"]
        lokasi_pilih = st.selectbox("2. Di mana lokasinya?", options=lokasi_opsi)

        lat_val, lon_val = (-5.3821, 105.2768)
        lokasi_final = lokasi_pilih
        if lokasi_pilih == "📍 Input Titik Koordinat Manual":
            c_lat, c_lon = st.columns(2)
            lat_val = c_lat.number_input("Lintang", value=-5.3971, format="%.4f")
            lon_val = c_lon.number_input("Bujur", value=105.2668, format="%.4f")
            lokasi_final = st.text_input("Nama Jalan / Desa / Kecamatan", value="Bandar Lampung")
        else:
            lat_val, lon_val = LOKASI_LAMPUNG[lokasi_pilih]

        kirim = st.form_submit_button("🚨 KIRIM LAPORAN SEKARANG", type="primary", use_container_width=True)

    if kirim:
        if not teks_laporan.strip():
            st.error("Mohon tulis singkat kejadian yang dialami sebelum mengirim.")
        else:
            st.session_state.warga_draft_teks = teks_laporan
            pred = predict_texts([teks_laporan.strip()], bundle=bundle, threshold_override=threshold_val)[0]
            kode_tiket = insert_report_with_prediction(
                teks=teks_laporan.strip(),
                lokasi_nama=lokasi_final.strip() or "Lokasi Warga",
                lintang=lat_val,
                bujur=lon_val,
                kanal="Portal Warga (PWA)",
                pred=pred,
            )
            st.session_state.warga_last_result = {
                "tiket": kode_tiket,
                "pred": pred,
                "lokasi": lokasi_final,
                "lat": lat_val,
                "lon": lon_val,
            }

    # 3. Kartu Konfirmasi Ringkas & Menenangkan (Tanpa Grafik Teknis Rumit)
    last_res = st.session_state.warga_last_result
    if last_res is not None:
        pred = last_res["pred"]
        is_unk = pred["is_unknown"]
        card_cls = "warga-ticket-card unknown" if is_unk else "warga-ticket-card"
        pesan_tindak = (
            "Laporan Anda terdeteksi sebagai kondisi baru/khusus dan otomatis masuk prioritas verifikasi cepat petugas."
            if is_unk
            else "Laporan Anda sudah diklasifikasikan dan diteruskan ke antrean respons BPBD / Basarnas."
        )
        st.markdown(
            f"""
            <div class="{card_cls}">
                <div style="font-size:0.85rem;font-weight:700;text-transform:uppercase;letter-spacing:0.04em;">
                    ✅ Laporan Terkirim
                </div>
                <div style="font-size:1.35rem;font-weight:800;margin:0.2rem 0;">
                    Nomor Tiket: {last_res['tiket']}
                </div>
                <div style="font-size:0.95rem;margin-bottom:0.35rem;">
                    <strong>Prioritas:</strong> {pred['prioritas']}<br>
                    <strong>Kategori:</strong> {pred['kategori']}<br>
                    <strong>Lokasi:</strong> {last_res['lokasi']}
                </div>
                <div style="font-size:0.88rem;opacity:0.92;">{pesan_tindak}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("🗺️ Lihat Titik Lokasi Laporan"):
            _render_mini_map(last_res["lat"], last_res["lon"], last_res["lokasi"])

    # 4. Lacak Status Tiket Cepat
    st.divider()
    st.markdown("**🔎 Lacak Status Laporan Anda**")
    c_t1, c_t2 = st.columns([2, 1])
    default_tiket = last_res["tiket"] if last_res else "SGP-0001"
    kode_cari = c_t1.text_input("Nomor Tiket", value=default_tiket, label_visibility="collapsed", placeholder="Contoh: SGP-0001")
    if c_t2.button("Cek Status", use_container_width=True):
        info = get_ticket_status(kode_cari)
        if not info:
            st.warning(f"Tiket `{kode_cari}` belum ditemukan.")
        else:
            st.info(
                f"**{info['kode_tiket']}** • Status: **{info['status_tiket']}** • {info['prioritas']}\n\n"
                f"📍 {info['lokasi_nama']} — Kategori: `{info['kategori']}`"
            )

    st.caption("📱 Tips PWA: Gunakan menu browser *Add to Home Screen* / *Install App* untuk memasang portal ini di ponsel.")
    with st.expander("🔐 Akses Portal Petugas / Pengembang"):
        b1, b2 = st.columns(2)
        if b1.button("Masuk Portal BPBD / Basarnas", use_container_width=True):
            switch_role_cb("petugas")
        if b2.button("Masuk Lab Pengembang", use_container_width=True):
            switch_role_cb("pengembang")
