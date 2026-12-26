"""
Portal Tipe 1: Pengembang & Peneliti Model (OWTL Research & Evaluation Lab).
Antarmuka kompleks & analitis: uji inferensi + bedah skor Energy/Softmax,
benchmark Tahap 1 & 2, uji batch CSV, serta inspeksi 6 tabel basis data & registri model.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_store import RESEARCH_METRICS, TEAM_MEMBERS
from database import (
    create_user,
    fetch_joined_reports,
    fetch_table_df,
    list_users,
    set_user_active,
    update_user_password,
)
from model_engine import predict_texts
from styles import render_raw_html


def _build_energy_gauge(energy: float, threshold: float) -> go.Figure:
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
            title={"text": f"Free Energy Score (Threshold: {threshold:.4f})"},
            gauge={
                "axis": {"range": [-8.0, 0.0]},
                "bar": {"color": bar_color},
                "threshold": {"line": {"color": "#EF4444", "width": 4}, "thickness": 0.8, "value": threshold},
                "steps": [
                    {"range": [-8.0, threshold], "color": "rgba(16, 185, 129, 0.15)"},
                    {"range": [threshold, 0.0], "color": "rgba(239, 68, 68, 0.15)"},
                ],
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=45, b=10))
    return fig


def render_pengembang_lab(bundle, threshold_val: float, temperature_val: float, current_user: dict = None) -> None:
    """Merender workspace penelitian lengkap dan manajemen akun untuk Admin/Pengembang."""
    render_raw_html(
        """
        <div class="dev-banner">
            <h2>🔬 SIGAP-OWTL Admin &amp; Developer Workbench</h2>
            <p>Evaluasi XLM-RoBERTa + Free Energy OWML, Kalibrasi Ambang Batas, Inspeksi Basis Data, &amp; Manajemen Akun.</p>
        </div>
        """
    )

    tab_inf, tab_bench, tab_batch, tab_db, tab_users = st.tabs(
        [
            "🧪 Bedah Inferensi & Sensitivitas Energy",
            "📊 Benchmark Tahap 1 & 2 (Slide 5 & 8)",
            "📂 Evaluasi Batch CSV",
            "🗄️ Inspeksi 6 Tabel DB & Retraining",
            "👥 Manajemen Akun (Auth)",
        ]
    )

    # ==========================================
    # TAB 1: UJI INFERENSI & BEDAH LOGIT/ENERGY
    # ==========================================
    with tab_inf:
        c_in, c_out = st.columns([1.0, 1.15], gap="large")
        with c_in:
            st.markdown("**Uji Kalimat Tunggal (Debug Model)**")
            sample_text = st.text_area(
                "Teks Masukan",
                value="Bendungan way rarem airnya meluap sampai ke pemukiman warga",
                height=120,
            )
            run_debug = st.button("🔬 Analisis Logit, Energy & Softmax", type="primary", use_container_width=True)

            st.markdown("**Uji Sensitivitas Ambang Batas (Perbandingan Threshold)**")
            st.caption(
                "Membandingkan keputusan OWML pada ambang Persentil 92 (`-3.5515`), "
                "Persentil 82 (`-3.8539`), dan ambang slider saat ini."
            )

        if run_debug or "dev_last_pred" not in st.session_state:
            if sample_text.strip():
                st.session_state.dev_last_pred = predict_texts(
                    [sample_text.strip()],
                    bundle=bundle,
                    threshold_override=threshold_val,
                    temperature=temperature_val,
                )[0]

        pred = st.session_state.get("dev_last_pred")
        with c_out:
            if pred:
                m1, m2, m3 = st.columns(3)
                m1.metric("Keputusan OWML", "UNKNOWN" if pred["is_unknown"] else "KNOWN")
                m2.metric("Skor Energy", f"{pred['energy']:.4f}", delta=f"{pred['margin']:+.4f}", delta_color="inverse")
                m3.metric("Top Known Class", pred["top_known_class"])

                st.plotly_chart(_build_energy_gauge(pred["energy"], pred["threshold"]), use_container_width=True)

        if pred:
            col_s1, col_s2 = st.columns([1.2, 1.0], gap="large")
            with col_s1:
                prob_df = pd.DataFrame(
                    [{"Kelas": k, "Probabilitas": v} for k, v in pred["probs"].items()]
                ).sort_values("Probabilitas", ascending=True)
                fig_prob = px.bar(
                    prob_df,
                    x="Probabilitas",
                    y="Kelas",
                    orientation="h",
                    title="Distribusi Probabilitas Softmax (8 Kelas Dikenal)",
                    height=300,
                    text_auto=".2%",
                )
                fig_prob.update_layout(margin=dict(l=0, r=10, t=35, b=0), xaxis_range=[0, 1])
                st.plotly_chart(fig_prob, use_container_width=True)

            with col_s2:
                st.markdown("**Simulasi Keputusan Lintas Threshold**")
                sim_rows = []
                for label_thr, thr in [
                    ("Persentil 92 (Notebook Awal)", -3.5515),
                    ("Persentil 82 (Prototipe Final)", -3.8539),
                    ("Slider Aktif Saat Ini", threshold_val),
                ]:
                    is_u = pred["energy"] > thr
                    sim_rows.append(
                        {
                            "Konfigurasi": label_thr,
                            "Threshold": thr,
                            "Margin (E - Thr)": round(pred["energy"] - thr, 4),
                            "Keputusan": "UNKNOWN_NEW_CLASS" if is_u else pred["top_known_class"],
                        }
                    )
                st.dataframe(pd.DataFrame(sim_rows), use_container_width=True, hide_index=True)

    # ==========================================
    # TAB 2: BENCHMARK TAHAP 1 & 2
    # ==========================================
    with tab_bench:
        d_info = RESEARCH_METRICS["dataset_info"]
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Backbone Terpilih", "XLM-RoBERTa")
        r2.metric("Closed Accuracy / F1", "76.67% / 75.86%")
        r3.metric("OWML Terbaik (Energy AUROC)", "0.7731")
        r4.metric("Dataset Bersih HumAID", f"{d_info['total_bersih']:,}")

        st.info(
            f"**Skema Dataset:** {d_info['sumber']} • **8 Kelas Dikenal** & **2 Kelas Unknown** "
            f"({', '.join(d_info['unknown_classes'])}). Panjang teks: {d_info['panjang_kata']}."
        )

        col_b1, col_b2 = st.columns(2, gap="large")
        with col_b1:
            st.markdown("**Tahap 1: Perbandingan 3 Transformer (`closed_test`: 1.440 data)**")
            df_s1 = pd.DataFrame(RESEARCH_METRICS["stage1_backbone"])
            st.dataframe(df_s1, use_container_width=True, hide_index=True)
            df_s1_m = df_s1.melt(id_vars="Model", value_vars=["Closed Accuracy", "Closed Macro F1"], var_name="Metrik", value_name="Nilai")
            fig_s1 = px.bar(df_s1_m, x="Model", y="Nilai", color="Metrik", barmode="group", text_auto=".4f", height=270)
            fig_s1.update_layout(yaxis_range=[0.70, 0.80], margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_s1, use_container_width=True)

        with col_b2:
            st.markdown("**Tahap 2: 9 Kombinasi Model × Metode OWML (`open_world_test`: 2.890 data)**")
            df_s2 = pd.DataFrame(RESEARCH_METRICS["stage2_owml"])
            st.dataframe(df_s2, use_container_width=True, hide_index=True, height=390)

        st.divider()
        c_cal, c_cls = st.columns([1.0, 1.2], gap="large")
        with c_cal:
            st.markdown("**Kalibrasi Ambang Batas Notebook (`Salinan_dari_Fix (2).ipynb`)**")
            st.dataframe(pd.DataFrame(RESEARCH_METRICS["threshold_comparison"]), use_container_width=True, hide_index=True)
            st.caption(
                f"Catatan: Run ulang pada notebook mencatat AUROC `{RESEARCH_METRICS['notebook_auroc']:.4f}`, "
                "sedangkan benchmark komparatif utama pada Slide 8 mencatat AUROC `0.7731` dan AUPR `0.7596`."
            )
            split_df = pd.DataFrame([{"Split": k, "Jumlah": v} for k, v in RESEARCH_METRICS["dataset_splits"].items()])
            fig_split = px.bar(split_df, x="Split", y="Jumlah", text_auto=True, height=220, title="Distribusi Split Dataset")
            fig_split.update_layout(margin=dict(l=0, r=0, t=35, b=0))
            st.plotly_chart(fig_split, use_container_width=True)

        with c_cls:
            st.markdown("**Laporan Klasifikasi per Kelas (Ambang Persentil 82: `-3.8539`)**")
            st.dataframe(pd.DataFrame(RESEARCH_METRICS["per_class_final"]), use_container_width=True, hide_index=True, height=365)

        with st.expander("👥 Tim Peneliti SIGAP-OWTL"):
            st.dataframe(pd.DataFrame(TEAM_MEMBERS), use_container_width=True, hide_index=True)

    # ==========================================
    # TAB 3: EVALUASI BATCH CSV
    # ==========================================
    with tab_batch:
        st.markdown("Unggah file CSV (mis. `humaid_selected_cols.csv`) untuk mengevaluasi distribusi skor Energy pada batch data.")
        uploaded_csv = st.file_uploader("Pilih file CSV uji", type=["csv"], key="dev_csv_up")
        if uploaded_csv is not None:
            df_up = pd.read_csv(uploaded_csv)
            text_cols = [c for c in df_up.columns if df_up[c].dtype == "object"]
            if not text_cols:
                st.error("Tidak ditemukan kolom teks bertipe string pada CSV.")
            else:
                default_col = "teks_bersih_en" if "teks_bersih_en" in text_cols else text_cols[0]
                c_b1, c_b2 = st.columns(2)
                col_teks = c_b1.selectbox("Kolom Teks", options=text_cols, index=text_cols.index(default_col))
                max_rows = c_b2.slider("Maksimum Baris", min_value=10, max_value=min(500, len(df_up)), value=min(100, len(df_up)))

                if st.button("▶️ Jalankan Inferensi Batch", type="primary"):
                    sample_df = df_up.dropna(subset=[col_teks]).head(max_rows).copy()
                    preds = predict_texts(
                        sample_df[col_teks].astype(str).tolist(),
                        bundle=bundle,
                        threshold_override=threshold_val,
                        temperature=temperature_val,
                    )
                    res_df = pd.DataFrame(preds)[["text", "kategori", "top_known_class", "energy", "threshold", "margin", "status"]]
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
                        annotation_text=f"Threshold ({threshold_val:.3f})",
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)

                    st.download_button(
                        "⬇️ Unduh Hasil Evaluasi Batch (CSV)",
                        data=res_df.to_csv(index=False).encode("utf-8"),
                        file_name="dev_batch_owtl_eval.csv",
                        mime="text/csv",
                    )

    # ==========================================
    # TAB 4: INSPEKSI 6 TABEL BASIS DATA & RETRAINING
    # ==========================================
    with tab_db:
        st.markdown("**Inspeksi Skema Basis Data Relasional SIGAP-OWTL (6 Tabel — Slide 13)**")
        tbl_choice = st.selectbox(
            "Pilih Tabel",
            options=["registri_model", "laporan", "prediksi", "klaster_unknown", "label_petugas", "log_petugas"],
        )
        st.dataframe(fetch_table_df(tbl_choice), use_container_width=True, hide_index=True)

        st.divider()
        df_joined = fetch_joined_reports()
        st.download_button(
            "⬇️ Ekspor Dataset Gabungan (CSV) untuk Proses 5: Pelatihan Ulang Model",
            data=df_joined.to_csv(index=False).encode("utf-8"),
            file_name="sigap_owtl_retraining_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # ==========================================
    # TAB 5: MANAJEMEN AKUN PETUGAS & ADMIN
    # ==========================================
    with tab_users:
        st.markdown("**Daftar Akun Terdaftar (BPBD, Basarnas, & Admin)**")
        df_users = list_users()
        if not df_users.empty:
            df_show = df_users.copy()
            df_show["Status"] = df_show["aktif"].map({1: "Aktif", 0: "Nonaktif"})
            st.dataframe(
                df_show[["id_user", "username", "nama_lengkap", "role", "unit", "Status", "waktu_dibuat"]],
                use_container_width=True,
                hide_index=True,
            )

        c_u1, c_u2 = st.columns(2)
        with c_u1:
            st.markdown("**Tambah Akun Baru**")
            with st.form("admin_create_user"):
                new_username = st.text_input("Username")
                new_nama = st.text_input("Nama Lengkap")
                new_role = st.selectbox("Role", options=["petugas", "pengembang"])
                new_unit = st.selectbox(
                    "Unit / Instansi",
                    options=["BPBD-Lampung-01", "Basarnas-Lampung-02", "Admin-SIGAP"],
                )
                new_pass = st.text_input("Password (min. 8 karakter)", type="password")
                new_pass_confirm = st.text_input("Konfirmasi Password", type="password")
                btn_create = st.form_submit_button("➕ Buat Akun", type="primary", use_container_width=True)

            if btn_create:
                if new_pass != new_pass_confirm:
                    st.error("Konfirmasi password tidak cocok.")
                else:
                    try:
                        create_user(
                            username=new_username,
                            password=new_pass,
                            nama_lengkap=new_nama,
                            role=new_role,
                            unit=new_unit,
                        )
                        st.success(f"Akun `{new_username.strip().lower()}` berhasil ditambahkan.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

        with c_u2:
            st.markdown("**Ubah Password / Status Akun**")
            if df_users.empty:
                st.info("Belum ada akun.")
            else:
                user_options = {
                    int(row["id_user"]): f"{row['username']} ({row['unit']} • {row['role']})"
                    for _, row in df_users.iterrows()
                }
                sel_id = st.selectbox(
                    "Pilih Akun",
                    options=list(user_options.keys()),
                    format_func=lambda k: user_options[k],
                    key="admin_sel_user",
                )
                sel_row = df_users[df_users["id_user"] == sel_id].iloc[0]

                with st.form("admin_reset_pass"):
                    reset_pass = st.text_input("Password Baru (min. 8 karakter)", type="password")
                    reset_pass_confirm = st.text_input("Konfirmasi Password Baru", type="password")
                    btn_reset = st.form_submit_button("🔑 Simpan Password Baru", use_container_width=True)

                if btn_reset:
                    if reset_pass != reset_pass_confirm:
                        st.error("Konfirmasi password baru tidak cocok.")
                    else:
                        try:
                            update_user_password(sel_id, reset_pass)
                            st.success(f"Password untuk `{sel_row['username']}` diperbarui.")
                        except ValueError as exc:
                            st.error(str(exc))

                is_self = current_user is not None and int(current_user.get("id_user", -1)) == sel_id
                currently_active = bool(sel_row["aktif"])
                toggle_label = "🚫 Nonaktifkan Akun" if currently_active else "✅ Aktifkan Akun"
                if st.button(toggle_label, disabled=is_self, use_container_width=True):
                    set_user_active(sel_id, not currently_active)
                    st.rerun()
                if is_self:
                    st.caption("Akun yang sedang dipakai login tidak dapat dinonaktifkan.")
