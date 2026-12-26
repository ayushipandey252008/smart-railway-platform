"""Donut chart summarizing alert priority distribution."""

from __future__ import annotations
import streamlit as st
import plotly.graph_objects as go
from utils.api import fetch_alerts


def render_alert_summary(alerts: list[dict] | None = None) -> None:
    if alerts is None:
        try:
            alerts = fetch_alerts()
        except Exception:
            alerts = []

    summary = {"High": 0, "Medium": 0, "Low": 0}
    for alert in alerts:
        severity = alert.get("severity")
        if severity in summary:
            summary[severity] += 1

    labels = list(summary.keys())
    values = list(summary.values())
    total = sum(values)
    colors = ["#ef4444", "#f59e0b", "#22c55e"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker=dict(colors=colors, line=dict(color="#0b1220", width=2)),
                textinfo="none",
                hovertemplate="%{label}: %{value}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", y=-0.1, font=dict(color="#e5e9f0", size=11)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=10, b=10, l=10, r=10),
        height=280,
        annotations=[
            dict(
                text=f"<b>{total}</b><br><span style='font-size:11px;color:#8b98b3;'>Total</span>",
                x=0.5, y=0.5, font=dict(size=22, color="#e5e9f0"), showarrow=False,
            )
        ],
    )

    st.markdown('<div class="rw-card-title" style="font-size:0.95rem;">Alert Summary</div>', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
