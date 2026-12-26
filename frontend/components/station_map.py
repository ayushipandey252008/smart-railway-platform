"""
Station overview map.

Uses Folium (dark tiles) when streamlit-folium is available; otherwise
falls back to a stylized Plotly scatter-geo map of India with the same
color coding, so the dashboard never hard-fails on a missing optional
dependency.
"""

from __future__ import annotations
import streamlit as st
from utils.api import STATUS_COLOR
from utils.data_source import load_stations


def _stations() -> list[dict]:
    stations, _source = load_stations()
    return stations


def _render_folium_map(stations: list[dict]) -> bool:
    try:
        import folium
        from streamlit_folium import st_folium
    except ImportError:
        return False

    m = folium.Map(
        location=[22.9734, 78.6569],
        zoom_start=4.4,
        tiles="CartoDB dark_matter",
        control_scale=False,
    )
    for s in stations:
        if s.get("lat") is None or s.get("lon") is None:
            continue
        color = STATUS_COLOR.get(s["status"], "#3b82f6")
        folium.CircleMarker(
            location=[s["lat"], s["lon"]],
            radius=8,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            popup=f"{s['name']} — {s['active_alerts']} alerts — {s['status']}",
            tooltip=s["name"],
        ).add_to(m)

    st_folium(m, height=340, use_container_width=True, returned_objects=[])
    return True


def _render_plotly_fallback(stations: list[dict]) -> None:
    import plotly.graph_objects as go

    fig = go.Figure()
    for s in stations:
        if s.get("lat") is None or s.get("lon") is None:
            continue
        color = STATUS_COLOR.get(s["status"], "#3b82f6")
        fig.add_trace(
            go.Scattergeo(
                lon=[s["lon"]],
                lat=[s["lat"]],
                text=[f"{s['name']}<br>Alerts: {s['active_alerts']}<br>{s['status']}"],
                mode="markers",
                marker=dict(size=14, color=color, line=dict(width=1, color="#0b1220")),
                name=s["name"],
                hoverinfo="text",
            )
        )
    fig.update_geos(
        scope="asia",
        center=dict(lat=22.9, lon=79.0),
        projection_scale=5.2,
        showland=True,
        landcolor="#141d2f",
        showcountries=True,
        countrycolor="#243049",
        showcoastlines=True,
        coastlinecolor="#243049",
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=6, b=6, l=6, r=6),
        height=340,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_station_map(stations: list[dict] | None = None) -> None:
    if stations is None:
        stations = _stations()
    st.markdown('<div class="rw-card-title" style="font-size:0.95rem; margin-bottom:8px;">Station Overview</div>', unsafe_allow_html=True)
    with st.container():
        if not _render_folium_map(stations):
            _render_plotly_fallback(stations)

    # Compact station status chips beneath the map
    cols = st.columns(4)
    for i, s in enumerate(stations):
        color = STATUS_COLOR.get(s["status"], "#3b82f6")
        with cols[i % 4]:
            st.markdown(
                f"""
                <div class="rw-card" style="padding:8px 10px; margin-bottom:8px;">
                    <div style="font-size:0.78rem; font-weight:600;">{s['name']}</div>
                    <div style="font-size:0.7rem; color:#8b98b3;">{s['active_alerts']} alerts</div>
                    <div style="width:8px; height:8px; border-radius:50%; background:{color}; margin-top:4px;"></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
