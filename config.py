from __future__ import annotations

import streamlit as st

project_title = "Personal Market Risk Dashboard"


def configure_page() -> None:
    st.set_option("client.showSidebarNavigation", False)
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(135deg, #07111f 0%, #14213d 100%); color: #f4f7fb; }
        .block-container { padding-top: 1rem; padding-bottom: 2rem; }
        .stMetric { background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.12); border-radius: 14px; padding: 14px; }
        .hero-card {
            background: linear-gradient(135deg, rgba(24, 119, 242, 0.22), rgba(47, 197, 255, 0.16));
            border: 1px solid rgba(255,255,255,0.14);
            border-radius: 18px;
            padding: 22px 24px;
            margin-bottom: 18px;
        }
        .info-card {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.11);
            border-radius: 14px;
            padding: 16px;
            height: 100%;
        }
        .stButton > button {
            border-radius: 10px;
            border: 1px solid rgba(255,255,255,0.14);
            background: rgba(255,255,255,0.08);
            color: white;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
