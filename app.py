"""
SIGAP-OWTL: Router Multi-User (3 Tipe Pengguna dengan Gaya & UX Berbeda)
1. pengembang : Admin & Lab Evaluasi Model (Kompleks & Analitis, Full Auth)
2. petugas    : Dashboard Operasional BPBD & Basarnas (Ringkas & Padat, Full Auth)
3. warga      : Portal Laporan Masyarakat Umum (Responsive PWA Mobile-First, Tanpa Auth)
"""

import os

import streamlit as st

from data_store import DEFAULT_ENERGY_THRESHOLD, TEAM_MEMBERS
from database import (
    authenticate_user,
    count_users_by_role,
    create_user,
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
    "pengembang": "🔬 Admin & Pengembang (Lab & Manajemen)",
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

    if "auth_user" not in st.session_state:
        st.session_state.auth_user = None
    if "id_petugas" not in st.session_state:
        st.session_state.id_petugas = "BPBD-Lampung-01"
    if "model_dir" not in st.session_state:
        st.session_state.model_dir = os.getenv("SIGAP_MODEL_DIR", "./model_sigap_final")
    if "threshold_val" not in st.session_state:
        st.session_state.threshold_val = DEFAULT_ENERGY_THRESHOLD
    if "temperature_val" not in st.session_state:
        st.session_state.temperature_val = 1.0


def _is_authorized(role: str) -> bool:
    if role == "warga":
        return True
    user = st.session_state.get("auth_user")
    if not user:
        return False
    if role == "petugas":
        return user.get("role") in ("petugas", "pengembang")
    if role == "pengembang":
        return user.get("role") == "pengembang"
    return False


def _switch_role(new_role: str):
    st.session_state.active_role = new_role
    st.query_params["role"] = new_role
    st.rerun()


def _logout():
    st.session_state.auth_user = None
    st.rerun()


def _render_initial_admin_setup():
    """Form pembuatan akun Admin pertama jika belum ada akun pengembang di database."""
    st.markdown("### 🛡️ Setup Akun Admin Pertama")
    st.info(
        "Belum ada akun Admin terdaftar di basis data. "
        "Buat akun Admin utama terlebih dahulu untuk mengamankan akses panel Admin & pengelolaan akun BPBD/Basarnas."
    )
    with st.form("setup_initial_admin"):
        username = st.text_input("Username Admin", value="admin")
        nama_lengkap = st.text_input("Nama Lengkap", value="Administrator SIGAP-OWTL")
        password = st.text_input("Password (min. 8 karakter)", type="password")
        confirm_password = st.text_input("Konfirmasi Password", type="password")
        buat = st.form_submit_button("✅ Buat Akun Admin", type="primary", use_container_width=True)

    if buat:
        if password != confirm_password:
            st.error("Konfirmasi password tidak cocok.")
            return
        try:
            create_user(
                username=username,
                password=password,
                nama_lengkap=nama_lengkap,
                role="pengembang",
                unit="Admin-SIGAP",
            )
            user = authenticate_user(username, password, allowed_roles=["pengembang"])
            st.session_state.auth_user = user
            st.success("Akun Admin berhasil dibuat.")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))


def _render_role_gate(role: str):
    """Gerbang autentikasi penuh berbasis username & password untuk Petugas dan Admin."""
    current_user = st.session_state.get("auth_user")

    if role == "pengembang" and count_users_by_role("pengembang") == 0:
        _render_initial_admin_setup()
    elif role == "petugas":
        st.markdown("### 🚨 Login Operasional BPBD & Basarnas")
        st.caption("Masuk menggunakan akun resmi Petugas BPBD / Basarnas atau Admin.")
        if count_users_by_role() == 0:
            st.warning(
                "Belum ada akun terdaftar. Hubungi Admin atau atur akun awal melalui halaman Admin / environment variable."
            )
        with st.form("login_petugas"):
            username = st.text_input("Username", placeholder="Masukkan username...")
            password = st.text_input("Password", type="password", placeholder="Masukkan password...")
            masuk = st.form_submit_button("🔐 Masuk Dashboard", type="primary", use_container_width=True)

        if masuk:
            user = authenticate_user(username, password, allowed_roles=["petugas", "pengembang"])
            if user:
                st.session_state.auth_user = user
                st.session_state.id_petugas = user["unit"]
                st.rerun()
            else:
                st.error("Username atau password salah, atau akun tidak aktif.")

    elif role == "pengembang":
        st.markdown("### 🔬 Login Admin & Pengembang")
        if current_user and current_user.get("role") != "pengembang":
            st.info(
                f"Anda saat ini masuk sebagai `{current_user['username']}` ({current_user['unit']}). "
                "Silakan login dengan akun Admin untuk mengakses halaman ini."
            )
        with st.form("login_pengembang"):
            username = st.text_input("Username Admin", placeholder="Masukkan username admin...")
            password = st.text_input("Password", type="password", placeholder="Masukkan password...")
            masuk = st.form_submit_button("🔐 Masuk Panel Admin", type="primary", use_container_width=True)

        if masuk:
            user = authenticate_user(username, password, allowed_roles=["pengembang"])
            if user:
                st.session_state.auth_user = user
                st.rerun()
            else:
                st.error("Username atau password salah, atau akun bukan Admin.")

    if st.button("⬅️ Kembali ke Portal Warga"):
        _switch_role("warga")


def _render_sidebar(role: str, bundle):
    """Sidebar khusus Petugas dan Admin (kontrol sensitif hanya tampil setelah login)."""
    authorized = _is_authorized(role)
    auth_user = st.session_state.get("auth_user")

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

        if not authorized:
            st.divider()
            st.caption("Silakan login untuk mengakses menu operasional.")
            return

        st.divider()
        st.caption(
            f"**Akun Aktif:** `{auth_user['username']}`\n\n"
            f"**Unit:** `{auth_user['unit']}`\n\n"
            f"**Status Model:** {'🟢 XLM-RoBERTa Aktif' if bundle.mode == 'model' else '🟡 Simulasi UI'}\n\n"
            f"**Ambang Energy:** `{st.session_state.threshold_val:.4f}`"
        )

        if role == "petugas":
            st.divider()
            if auth_user["role"] == "pengembang":
                unit_options = ["BPBD-Lampung-01", "Basarnas-Lampung-02", "Admin-SIGAP"]
                cur_unit = st.session_state.id_petugas
                idx = unit_options.index(cur_unit) if cur_unit in unit_options else 0
                st.session_state.id_petugas = st.selectbox("Unit Petugas Aktif", options=unit_options, index=idx)
            else:
                st.session_state.id_petugas = auth_user["unit"]

            if st.button("🚪 Keluar Sesi Petugas", use_container_width=True):
                _logout()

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
            if st.button("🚪 Keluar Panel Admin", use_container_width=True):
                _logout()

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

    _render_sidebar(role, bundle)

    if role == "petugas":
        if not _is_authorized("petugas"):
            _render_role_gate("petugas")
            return
        render_petugas_dashboard(id_petugas=st.session_state.id_petugas, active_model_rec=active_model_rec)
        return

    if role == "pengembang":
        if not _is_authorized("pengembang"):
            _render_role_gate("pengembang")
            return
        render_pengembang_lab(
            bundle=bundle,
            threshold_val=st.session_state.threshold_val,
            temperature_val=st.session_state.temperature_val,
            current_user=st.session_state.auth_user,
        )


if __name__ == "__main__":
    main()
