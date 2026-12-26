"""Analytics overview cards and the hourly alerts/resolved line chart."""

from __future__ import annotations
import streamlit as st
import plotly.graph_objects as go
from data.mock_analytics import ANALYTICS_SUMMARY, HOURLY_ALERTS
from utils.api import fetch_alerts


def render_analytics_cards(alerts: list[dict] | None = None) -> None:
    if alerts is None:
        try:
            alerts = fetch_alerts()
        except Exception:
            alerts = []

    alerts_resolved = sum(1 for alert in alerts if alert.get("status") == "Resolved")

    cols = st.columns(4)
    cards = [
        # Mock: no passenger counts in railway.db
        ("Total Passengers", f"{ANALYTICS_SUMMARY['total_passengers']:,}", "🧑‍🤝‍🧑"),
        ("Alerts Resolved", str(alerts_resolved), "✅"),
        # Mock: no false-alert flag in railway.db
        ("False Alerts", str(ANALYTICS_SUMMARY["false_alerts"]), "⚠️"),
        # Mock: no response-time column in railway.db
        ("Response Time", f"{ANALYTICS_SUMMARY['response_time_min']} min", "⏱️"),
    ]
    for col, (title, value, icon) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="rw-card" style="height:100px;">
                    <div style="display:flex; justify-content:space-between;">
                        <div class="rw-card-title">{title}</div>
                        <div>{icon}</div>
                    </div>
                    <div class="rw-card-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_analytics_chart() -> None:
    df = HOURLY_ALERTS
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["time"], y=df["alerts"], mode="lines+markers", name="Alerts",
            line=dict(color="#ef4444", width=2), marker=dict(size=6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["time"], y=df["resolved"], mode="lines+markers", name="Resolved",
            line=dict(color="#3b82f6", width=2), marker=dict(size=6),
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e5e9f0"),
        legend=dict(orientation="h", y=1.15),
        margin=dict(t=30, b=10, l=10, r=10),
        height=320,
        xaxis=dict(gridcolor="#243049", showgrid=True),
        yaxis=dict(gridcolor="#243049", showgrid=True, title="Count"),
        hovermode="x unified",
    )
    st.markdown('<div class="rw-card-title" style="font-size:0.95rem;">Alerts vs Resolved (Hourly)</div>', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
