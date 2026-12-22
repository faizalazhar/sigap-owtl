"""
SIGAP-OWTL: Router Multi-User (3 Tipe Pengguna dengan Gaya & UX Berbeda)
1. pengembang : Lab Evaluasi & Riset Model (Kompleks & Analitis)
2. petugas    : Dashboard Operasional BPBD & Basarnas (Ringkas & Padat)
3. warga      : Portal Laporan Masyarakat Umum (Responsive PWA Mobile-First)
"""

import streamlit as st

from data_store import DEFAULT_ENERGY_THRESHOLD, TEAM_MEMBERS
from database import (
    get_active_model_record,
    init_database,
    reset_database,
    update_active_model_threshold,
)
from model_engine import load_model_bundle
from styles import inject_portal_css
from views.pengembang_lab import render_pengembang_lab
from views.petugas_dashboard import render_petugas_dashboard
from views.warga_portal import render_warga_portal

ROLE_LABELS = {
    "warga": "📱 Masyarakat Umum (Portal Warga PWA)",
    "petugas": "🚨 BPBD & Basarnas (Dashboard Ops)",
    "pengembang": "🔬 Pengembang (Evaluasi & Riset)",
}

DEMO_PINS = {
    "petugas": "sigap123",
    "pengembang": "dev-owtl",
}

st.set_page_config(
    page_title="SIGAP-OWTL | Multi-User Portal Bencana",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_resource(show_spinner="Memuat model XLM-RoBERTa + konfigurasi OWML...")
def get_cached_bundle(model_dir: str):
    return load_model_bundle(model_dir)


def _init_session():
    init_database()
    qp_role = st.query_params.get("role", None)
    if "active_role" not in st.session_state:
        st.session_state.active_role = qp_role if qp_role in ROLE_LABELS else "warga"
    elif qp_role in ROLE_LABELS and qp_role != st.session_state.active_role:
        st.session_state.active_role = qp_role

    if "auth_petugas" not in st.session_state:
        st.session_state.auth_petugas = False
    if "auth_pengembang" not in st.session_state:
        st.session_state.auth_pengembang = False
    if "id_petugas" not in st.session_state:
        st.session_state.id_petugas = "BPBD-Lampung-01"
    if "model_dir" not in st.session_state:
        st.session_state.model_dir = "./model_sigap_final"
    if "threshold_val" not in st.session_state:
        st.session_state.threshold_val = DEFAULT_ENERGY_THRESHOLD
    if "temperature_val" not in st.session_state:
        st.session_state.temperature_val = 1.0


def _switch_role(new_role: str):
    st.session_state.active_role = new_role
    st.query_params["role"] = new_role
    st.rerun()


def _render_role_gate(role: str):
    """Gerbang autentikasi ringan untuk Petugas (BPBD/Basarnas) dan Pengembang."""
    if role == "petugas":
        st.markdown("### 🚨 Login Operasional BPBD & Basarnas")
        st.caption(f"Mode demo aktif — PIN default: `{DEMO_PINS['petugas']}` (atau gunakan tombol Masuk Cepat).")
        with st.form("login_petugas"):
            unit = st.selectbox("Pilih Unit / Instansi", ["BPBD-Lampung-01", "Basarnas-Lampung-02"])
            pin = st.text_input("PIN Petugas", type="password", placeholder="Masukkan PIN...")
            c1, c2 = st.columns(2)
            masuk = c1.form_submit_button("🔐 Masuk Dashboard", type="primary", use_container_width=True)
            demo_btn = c2.form_submit_button("⚡ Masuk Cepat (Demo)", use_container_width=True)

        if masuk:
            if pin == DEMO_PINS["petugas"]:
                st.session_state.id_petugas = unit
                st.session_state.auth_petugas = True
                st.rerun()
            else:
                st.error("PIN salah. Gunakan `sigap123` untuk demo.")
        elif demo_btn:
            st.session_state.id_petugas = unit
            st.session_state.auth_petugas = True
            st.rerun()

    elif role == "pengembang":
        st.markdown("### 🔬 Login Pengembang & Peneliti Model")
        st.caption(f"Mode demo aktif — Kode akses default: `{DEMO_PINS['pengembang']}`.")
        with st.form("login_pengembang"):
            kode = st.text_input("Kode Akses Lab", type="password", placeholder="Masukkan kode akses...")
            c1, c2 = st.columns(2)
            masuk = c1.form_submit_button("🔐 Buka Lab Riset", type="primary", use_container_width=True)
            demo_btn = c2.form_submit_button("⚡ Masuk Cepat (Demo)", use_container_width=True)

        if masuk:
            if kode == DEMO_PINS["pengembang"]:
                st.session_state.auth_pengembang = True
                st.rerun()
            else:
                st.error("Kode akses salah. Gunakan `dev-owtl` untuk demo.")
        elif demo_btn:
            st.session_state.auth_pengembang = True
            st.rerun()

    if st.button("⬅️ Kembali ke Portal Warga"):
        _switch_role("warga")


def _render_sidebar(role: str, bundle, active_model_rec: dict):
    """Sidebar khusus Petugas dan Pengembang (tersembunyi pada Portal Warga PWA)."""
    with st.sidebar:
        st.markdown("### 🔀 Pindah Tipe User")
        pilihan = st.radio(
            "Portal Aktif",
            options=list(ROLE_LABELS.keys()),
            format_func=lambda k: ROLE_LABELS[k],
            index=list(ROLE_LABELS.keys()).index(role),
            label_visibility="collapsed",
        )
        if pilihan != role:
            _switch_role(pilihan)

        st.divider()
        st.caption(
            f"**Status Model:** {'🟢 XLM-RoBERTa Aktif' if bundle.mode == 'model' else '🟡 Simulasi UI'}\n\n"
            f"**Ambang Energy:** `{st.session_state.threshold_val:.4f}`"
        )

        if role == "petugas":
            st.divider()
            st.session_state.id_petugas = st.selectbox(
                "Unit Petugas Aktif",
                options=["BPBD-Lampung-01", "Basarnas-Lampung-02"],
                index=0 if "BPBD" in st.session_state.id_petugas else 1,
            )
            if st.button("🚪 Keluar Sesi Petugas", use_container_width=True):
                st.session_state.auth_petugas = False
                _switch_role("warga")

        elif role == "pengembang":
            st.divider()
            st.subheader("⚙️ Parameter Riset OWML")
            st.session_state.model_dir = st.text_input("Direktori Model", value=st.session_state.model_dir)
            st.session_state.threshold_val = st.slider(
                "Energy Threshold",
                min_value=-7.0,
                max_value=-1.0,
                value=float(st.session_state.threshold_val),
                step=0.05,
            )
            if st.button("💾 Simpan Ambang ke Registri", use_container_width=True):
                update_active_model_threshold(st.session_state.threshold_val)
                st.toast(f"Ambang disimpan: {st.session_state.threshold_val:.4f}")

            st.session_state.temperature_val = st.slider(
                "Temperature (T)",
                min_value=0.5,
                max_value=3.0,
                value=float(st.session_state.temperature_val),
                step=0.1,
            )
            st.divider()
            if st.button("🔄 Reset Basis Data (sigap_owtl.db)", use_container_width=True):
                reset_database()
                st.rerun()
            if st.button("🚪 Keluar Lab Pengembang", use_container_width=True):
                st.session_state.auth_pengembang = False
                _switch_role("warga")

        st.divider()
        with st.expander("👥 Tim Peneliti SIGAP-OWTL"):
            for m in TEAM_MEMBERS:
                st.caption(f"• {m['nama']} — `{m['nim']}`")


def main():
    _init_session()
    role = st.session_state.active_role
    inject_portal_css(role)

    bundle = get_cached_bundle(st.session_state.model_dir)
    active_model_rec = get_active_model_record()

    if role == "warga":
        render_warga_portal(bundle=bundle, threshold_val=st.session_state.threshold_val, switch_role_cb=_switch_role)
        return

    _render_sidebar(role, bundle, active_model_rec)

    if role == "petugas":
        if not st.session_state.auth_petugas:
            _render_role_gate("petugas")
            return
        render_petugas_dashboard(id_petugas=st.session_state.id_petugas, active_model_rec=active_model_rec)
        return

    if role == "pengembang":
        if not st.session_state.auth_pengembang:
            _render_role_gate("pengembang")
            return
        render_pengembang_lab(
            bundle=bundle,
            threshold_val=st.session_state.threshold_val,
            temperature_val=st.session_state.temperature_val,
        )


if __name__ == "__main__":
    main()
