"""
Central styling module.

All custom CSS for the Smart Railway AI Platform lives here so that the
dark navy / RPF control-room aesthetic stays consistent across every page.
"""

import streamlit as st

# Core color tokens used throughout the app (also referenced by chart code).
COLORS = {
    "bg": "#0b1220",
    "bg_alt": "#0f172a",
    "card": "#141d2f",
    "card_alt": "#182338",
    "border": "#243049",
    "text": "#e5e9f0",
    "text_muted": "#8b98b3",
    "accent": "#3b82f6",
    "accent_soft": "#1e3a5f",
    "green": "#22c55e",
    "yellow": "#f59e0b",
    "red": "#ef4444",
}


def inject_global_css() -> None:
    """Inject the global dark theme CSS. Call once near the top of app.py."""
    st.markdown(
        f"""
        <style>
        /* Hide default Streamlit chrome */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        header {{visibility: hidden;}}

        html, body, [class*="css"] {{
            font-family: "Segoe UI", "Inter", sans-serif;
        }}

        .stApp {{
            background-color: {COLORS['bg']};
            color: {COLORS['text']};
        }}

        section[data-testid="stSidebar"] {{
            background-color: {COLORS['bg_alt']};
            border-right: 1px solid {COLORS['border']};
        }}

        div.block-container {{
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }}

        /* Generic card */
        .rw-card {{
            background-color: {COLORS['card']};
            border: 1px solid {COLORS['border']};
            border-radius: 10px;
            padding: 16px 18px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.35);
        }}

        .rw-card-title {{
            font-size: 0.78rem;
            color: {COLORS['text_muted']};
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 6px;
        }}

        .rw-card-value {{
            font-size: 1.9rem;
            font-weight: 700;
            color: {COLORS['text']};
        }}

        .rw-stat-card {{
            background-color: {COLORS['card']};
            border: 1px solid {COLORS['border']};
            border-radius: 10px;
            padding: 10px 12px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.35);
            min-height: 96px;
            max-height: 96px;
            overflow: hidden;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 2px;
        }}

        .rw-stat-title {{
            font-size: 0.58rem;
            color: {COLORS['text_muted']};
            text-transform: uppercase;
            letter-spacing: 0.03em;
            line-height: 1.15;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            flex-shrink: 0;
        }}

        .rw-stat-value {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {COLORS['text']};
            line-height: 1.1;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            flex-shrink: 0;
        }}

        .rw-stat-icon {{
            font-size: 0.85rem;
            line-height: 1;
            flex-shrink: 0;
        }}

        .rw-stat-badge-wrap {{
            overflow: hidden;
            flex-shrink: 0;
        }}

        .rw-badge {{
            display: inline-block;
            padding: 1px 8px;
            border-radius: 999px;
            font-size: 0.58rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            max-width: 100%;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            vertical-align: middle;
        }}

        .rw-badge-green {{ background: rgba(34,197,94,0.15); color: {COLORS['green']}; }}
        .rw-badge-yellow {{ background: rgba(245,158,11,0.15); color: {COLORS['yellow']}; }}
        .rw-badge-red {{ background: rgba(239,68,68,0.15); color: {COLORS['red']}; }}
        .rw-badge-blue {{ background: rgba(59,130,246,0.15); color: {COLORS['accent']}; }}

        .rw-divider {{
            border: none;
            border-top: 1px solid {COLORS['border']};
            margin: 10px 0;
        }}

        .rw-header-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {COLORS['text']};
            line-height: 1.1;
        }}
        .rw-header-subtitle {{
            font-size: 0.72rem;
            color: {COLORS['text_muted']};
            letter-spacing: 0.03em;
        }}

        .rw-camera-frame {{
            background: #0a0f1a;
            border: 1px dashed {COLORS['border']};
            border-radius: 8px;
            position: relative;
            overflow: hidden;
            aspect-ratio: 16 / 9;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 6px;
        }}

        .rw-upload-hint {{
            font-size: 0.65rem;
            color: {COLORS['text_muted']};
            text-align: center;
            margin: 4px 0 6px 0;
        }}

        .rw-report-header {{
            background: linear-gradient(135deg, {COLORS['card_alt']} 0%, {COLORS['card']} 100%);
            border: 1px solid {COLORS['border']};
            border-left: 4px solid {COLORS['red']};
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 14px;
        }}

        .rw-report-header-title {{
            font-size: 1.1rem;
            font-weight: 700;
            color: {COLORS['text']};
            margin-bottom: 4px;
        }}

        .rw-report-header-sub {{
            font-size: 0.72rem;
            color: {COLORS['text_muted']};
        }}

        .rw-live-dot {{
            color: {COLORS['red']};
            font-weight: 700;
            font-size: 0.7rem;
        }}

        .rw-timeline-item {{
            border-left: 2px solid {COLORS['border']};
            padding-left: 14px;
            padding-bottom: 16px;
            position: relative;
            margin-left: 6px;
        }}
        .rw-timeline-dot {{
            position: absolute;
            left: -7px;
            top: 2px;
            width: 12px;
            height: 12px;
            border-radius: 50%;
        }}

        /* Sidebar nav buttons */
        section[data-testid="stSidebar"] button {{
            width: 100%;
            text-align: left;
            border-radius: 8px !important;
        }}

        /* Streamlit buttons general polish */
        .stButton>button {{
            border-radius: 8px;
            border: 1px solid {COLORS['border']};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_badge(text: str, color: str) -> str:
    """Return an HTML badge span. color one of: green, yellow, red, blue."""
    return f'<span class="rw-badge rw-badge-{color}">{text}</span>'


def severity_to_color(severity: str) -> str:
    return {"High": "red", "Medium": "yellow", "Low": "green"}.get(severity, "blue")


def status_to_color(status: str) -> str:
    return {
        "Safe": "green",
        "Online": "green",
        "Normal Activity": "green",
        "Warning": "yellow",
        "Offline": "yellow",
        "Critical": "red",
    }.get(status, "blue")
