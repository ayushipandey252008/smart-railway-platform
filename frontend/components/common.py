"""Small reusable UI-building blocks shared by multiple components/pages."""

from __future__ import annotations
import streamlit as st
from utils.styles import status_badge


def section_title(title: str, subtitle: str | None = None) -> None:
    st.markdown(
        f"""
        <div style="margin: 6px 0 10px 0;">
            <div style="font-size:1.05rem; font-weight:700;">{title}</div>
            {f'<div style="font-size:0.8rem; color:#8b98b3;">{subtitle}</div>' if subtitle else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def card_open(extra_style: str = "") -> None:
    st.markdown(f'<div class="rw-card" style="{extra_style}">', unsafe_allow_html=True)


def card_close() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def badge_for_status(label: str, color: str) -> str:
    return status_badge(label, color)


def empty_state(message: str) -> None:
    st.markdown(
        f'<div class="rw-card" style="text-align:center; color:#8b98b3; padding:28px;">{message}</div>',
        unsafe_allow_html=True,
    )
