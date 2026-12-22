"""
Konfigurasi gaya visual & meta PWA yang berbeda untuk masing-masing tipe pengguna:
1. pengembang : Technical Lab / Research Workbench (kompleks & analitis)
2. petugas    : BPBD & Basarnas Command Dashboard (ringkas, padat, siap pantau)
3. warga      : Portal Masyarakat PWA Mobile-First (sederhana, cepat, responsif)
"""

import streamlit as st


def inject_portal_css(role: str) -> None:
    """Menyuntikkan meta PWA + CSS khusus sesuai peran pengguna aktif."""
    common_pwa = """
    <link rel="manifest" href="/app/static/manifest.json">
    <meta name="theme-color" content="#DC2626">
    <meta name="apple-mobile-web-app-capable" content="yes">
    <meta name="apple-mobile-web-app-status-bar-style" content="default">
    <meta name="apple-mobile-web-app-title" content="SIGAP Warga">
    <link rel="apple-touch-icon" href="/app/static/icon.svg">
    """

    if role == "warga":
        st.markdown(
            common_pwa
            + """
            <style>
            /* Portal Warga: Mobile-first PWA, fokus kecepatan lapor */
            [data-testid="stSidebar"] { display: none; }
            [data-testid="collapsedControl"] { display: none; }
            .block-container {
                max-width: 680px !important;
                padding-top: 1.25rem !important;
                padding-bottom: 2.5rem !important;
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }
            .warga-hero {
                background: linear-gradient(135deg, #DC2626 0%, #EA580C 100%);
                color: #FFFFFF;
                padding: 1.15rem 1.25rem;
                border-radius: 16px;
                margin-bottom: 1rem;
                box-shadow: 0 8px 20px rgba(220, 38, 38, 0.18);
            }
            .warga-hero h1 {
                margin: 0;
                font-size: 1.4rem;
                line-height: 1.25;
                color: #FFFFFF !important;
            }
            .warga-hero p {
                margin: 0.35rem 0 0 0;
                font-size: 0.92rem;
                opacity: 0.95;
            }
            .warga-ticket-card {
                background: #ECFDF5;
                border: 1.5px solid #10B981;
                border-radius: 14px;
                padding: 1rem 1.1rem;
                margin-top: 0.75rem;
                color: #064E3B;
            }
            .warga-ticket-card.unknown {
                background: #F5F3FF;
                border-color: #8B5CF6;
                color: #3B0764;
            }
            .stButton > button, .stFormSubmitButton > button {
                min-height: 46px;
                border-radius: 12px !important;
                font-weight: 600 !important;
                font-size: 0.95rem !important;
            }
            textarea, input, select {
                border-radius: 12px !important;
                font-size: 1rem !important;
            }
            @media (max-width: 640px) {
                .block-container {
                    padding-top: 0.75rem !important;
                    padding-left: 0.7rem !important;
                    padding-right: 0.7rem !important;
                }
                .warga-hero h1 { font-size: 1.2rem; }
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

    elif role == "petugas":
        st.markdown(
            common_pwa
            + """
            <style>
            /* Dashboard BPBD & Basarnas: Ringkas, Padat, High-Density Command Center */
            .block-container {
                max-width: 100% !important;
                padding-top: 1.1rem !important;
                padding-bottom: 1.5rem !important;
                padding-left: 1.5rem !important;
                padding-right: 1.5rem !important;
            }
            .ops-banner {
                background: linear-gradient(90deg, #0F172A 0%, #1E293B 100%);
                color: #F8FAFC;
                padding: 0.85rem 1.2rem;
                border-radius: 10px;
                border-left: 6px solid #F59E0B;
                margin-bottom: 0.85rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 0.5rem;
            }
            .ops-banner h2 {
                margin: 0;
                font-size: 1.2rem;
                color: #F8FAFC !important;
            }
            .ops-badge {
                background: rgba(245, 158, 11, 0.18);
                border: 1px solid #F59E0B;
                color: #FDE68A;
                padding: 0.2rem 0.65rem;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 600;
            }
            [data-testid="stMetric"] {
                background: #F8FAFC;
                border: 1px solid #CBD5E1;
                border-radius: 8px;
                padding: 0.55rem 0.75rem !important;
            }
            @media (prefers-color-scheme: dark) {
                [data-testid="stMetric"] {
                    background: #1E293B;
                    border-color: #334155;
                }
            }
            .stButton > button {
                min-height: 38px;
                border-radius: 8px !important;
                font-weight: 600 !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

    else:
        # role == "pengembang"
        st.markdown(
            common_pwa
            + """
            <style>
            /* Workspace Pengembang & Peneliti: Technical Lab */
            .block-container {
                max-width: 1360px !important;
                padding-top: 1.25rem !important;
                padding-bottom: 2rem !important;
            }
            .dev-banner {
                background: linear-gradient(135deg, #1E1B4B 0%, #312E81 100%);
                color: #EEF2FF;
                padding: 1rem 1.3rem;
                border-radius: 12px;
                border-left: 6px solid #818CF8;
                margin-bottom: 1rem;
            }
            .dev-banner h2 {
                margin: 0;
                font-size: 1.28rem;
                color: #FFFFFF !important;
            }
            .dev-banner p {
                margin: 0.25rem 0 0 0;
                font-size: 0.88rem;
                color: #C7D2FE;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
