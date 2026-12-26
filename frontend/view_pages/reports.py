"""Reports page — generate and download incident summary reports."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import streamlit as st

from components.common import section_title
from utils.api import filter_alerts
from utils.data_source import load_alerts, load_stations


def _build_report_df(alerts: list[dict], station, incident_type, severity) -> pd.DataFrame:
    filtered = filter_alerts(alerts, severity=severity, station=station, alert_type=incident_type)
    df = pd.DataFrame(filtered)
    if df.empty:
        return df
    return df[["id", "type", "severity", "station", "platform", "camera", "time", "status", "confidence"]]


def _report_header(date_from, date_to, station, incident_type, severity) -> None:
    st.markdown(
        f"""
        <div class="rw-report-header">
            <div class="rw-report-header-title">🚂 Indian Railways — Safety Incident Report</div>
            <div class="rw-report-header-sub">
                Smart Railway AI Platform &nbsp;·&nbsp;
                Period: {date_from.strftime('%d %b %Y')} – {date_to.strftime('%d %b %Y')} &nbsp;·&nbsp;
                Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}
            </div>
            <div class="rw-report-header-sub" style="margin-top:4px;">
                Filters: Station = {station} · Type = {incident_type} · Severity = {severity}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _summary_cards(total: int, resolved: int, active: int, false_alerts: int) -> None:
    cards = [
        ("Total Incidents", str(total), f"{total} recorded", "blue"),
        ("Resolved", str(resolved), f"{round(resolved / total * 100) if total else 0}% resolved", "green"),
        ("Active", str(active), "Needs attention" if active else "None open", "red"),
        ("False Alerts", str(false_alerts), "Below threshold", "yellow"),
        ("Avg Response", "2.3 min", "Within SLA", "blue"),
    ]
    cols = st.columns(5)
    for col, (label, value, badge, color) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="rw-stat-card" style="min-height:88px; max-height:88px;">
                    <div class="rw-stat-title">{label}</div>
                    <div class="rw-stat-value">{value}</div>
                    <div class="rw-stat-badge-wrap">
                        <span class="rw-badge rw-badge-{color}">{badge}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _styled_dataframe(df: pd.DataFrame) -> None:
    st.markdown(
        """
        <div style="font-size:0.78rem; font-weight:600; color:#8b98b3; text-transform:uppercase;
                    letter-spacing:0.04em; margin:14px 0 8px 0;">Incident Records</div>
        """,
        unsafe_allow_html=True,
    )

    styled = df.copy()
    styled.columns = [
        "Alert ID", "Incident Type", "Severity", "Station",
        "Platform", "Camera", "Time", "Status", "Confidence %",
    ]

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        height=min(420, 38 + len(styled) * 35),
        column_config={
            "Alert ID": st.column_config.TextColumn(width="small"),
            "Incident Type": st.column_config.TextColumn(width="medium"),
            "Severity": st.column_config.TextColumn(width="small"),
            "Station": st.column_config.TextColumn(width="medium"),
            "Platform": st.column_config.TextColumn(width="small"),
            "Camera": st.column_config.TextColumn(width="small"),
            "Time": st.column_config.TextColumn(width="small"),
            "Status": st.column_config.TextColumn(width="small"),
            "Confidence %": st.column_config.NumberColumn(format="%.1f"),
        },
    )


def _safe_text(text: str, max_len: int = 30) -> str:
    """Sanitize text for PDF cells — fpdf2 only supports Latin-1."""
    clean = str(text).encode("latin-1", errors="replace").decode("latin-1")
    return clean if len(clean) <= max_len else clean[: max_len - 3] + "..."


def _try_build_pdf(summary: dict, df: pd.DataFrame, meta: dict) -> bytes | None:
    """Build a formatted PDF report; return None if fpdf isn't installed."""
    try:
        from fpdf import FPDF
    except ImportError:
        return None

    pdf = FPDF()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    w = pdf.w - pdf.l_margin - pdf.r_margin

    # Header banner
    pdf.set_fill_color(20, 29, 47)
    pdf.rect(pdf.l_margin, pdf.get_y(), w, 28, style="F")
    pdf.set_xy(pdf.l_margin + 4, pdf.get_y() + 4)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(229, 233, 240)
    pdf.cell(w - 8, 8, "Smart Railway AI Platform", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(pdf.l_margin + 4)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(139, 152, 179)
    pdf.cell(w - 8, 6, "Indian Railways - Safety Incident Report", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(w, 5, _safe_text(f"Generated: {meta['generated']}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(w, 5, _safe_text(f"Period: {meta['period']}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(w, 5, _safe_text(f"Filters: {meta['filters']}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Summary section
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(w, 7, "Executive Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for key, value in summary.items():
        pdf.cell(w, 5, _safe_text(f"  {key}: {value}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Table
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(w, 7, "Incident Records", new_x="LMARGIN", new_y="NEXT")

    if df.empty:
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(w, 6, "No incidents match the selected criteria.", new_x="LMARGIN", new_y="NEXT")
    else:
        headers = ["ID", "Type", "Severity", "Station", "Status"]
        base_widths = [24, 52, 22, 42, 26]
        scale = w / sum(base_widths)
        col_widths = [bw * scale for bw in base_widths]

        pdf.set_font("Helvetica", "B", 8)
        pdf.set_fill_color(30, 41, 59)
        pdf.set_text_color(229, 233, 240)
        for header, col_w in zip(headers, col_widths):
            pdf.cell(col_w, 7, header, border=1, fill=True)
        pdf.ln()

        pdf.set_font("Helvetica", "", 7)
        pdf.set_text_color(0, 0, 0)
        fill = False
        for _, row in df.iterrows():
            values = [
                str(row["id"]),
                str(row["type"]),
                str(row["severity"]),
                str(row["station"]),
                str(row["status"]),
            ]
            if fill:
                pdf.set_fill_color(245, 247, 250)
            for value, col_w in zip(values, col_widths):
                max_chars = max(8, int(col_w / 1.8))
                pdf.cell(col_w, 6, _safe_text(value, max_chars), border=1, fill=fill)
            pdf.ln()
            fill = not fill

    # Footer
    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(w, 5, "Confidential - For internal use only. Smart Railway AI Platform.", new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())


def render() -> None:
    section_title("Reports", "Generate incident and safety reports")

    alerts, alert_source = load_alerts()
    stations, station_source = load_stations()
    if alert_source != "api" or station_source != "api":
        st.caption("Showing mock report data because the backend is unavailable.")

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            date_from = st.date_input("Date From", value=date.today())
        with c2:
            date_to = st.date_input("Date To", value=date.today())
        with c3:
            station = st.selectbox("Station", ["All"] + [s["name"] for s in stations])
        with c4:
            incident_type = st.selectbox(
                "Incident Type",
                ["All", "Person on Track", "Object on Track", "Unattended Bag", "High Crowd Density", "Normal Activity"],
            )
        with c5:
            severity = st.selectbox("Severity", ["All", "High", "Medium", "Low"])

        generate = st.button("Generate Report", type="primary", use_container_width=True)

    if generate or "report_df" in st.session_state:
        # Date From/To stay in the UI; alerts only store display times (e.g. "10:23 AM"), not dates.
        df = _build_report_df(alerts, station, incident_type, severity)
        st.session_state["report_df"] = df

        total = len(df)
        resolved = len(df[df["status"] == "Resolved"]) if not df.empty else 0
        active = len(df[df["status"] == "Active"]) if not df.empty else 0
        # Mock: railway.db has no false-alert flag or response-time column.
        false_alerts = 4

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        _report_header(date_from, date_to, station, incident_type, severity)
        _summary_cards(total, resolved, active, false_alerts)
        st.caption("False Alerts and Avg Response are mock values — they are not stored in the database.")

        if df.empty:
            st.info("No incidents match the selected criteria.")
        else:
            _styled_dataframe(df)

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            d1, d2 = st.columns(2)
            csv_bytes = df.to_csv(index=False).encode("utf-8")

            summary = {
                "Total Incidents": total,
                "Resolved": resolved,
                "Active": active,
                "False Alerts": false_alerts,
                "Avg Response Time": "2.3 min",
            }
            meta = {
                "generated": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                "period": f"{date_from.strftime('%d %b %Y')} - {date_to.strftime('%d %b %Y')}",
                "filters": f"Station={station}, Type={incident_type}, Severity={severity}",
            }
            pdf_bytes = _try_build_pdf(summary, df, meta)

            with d1:
                st.download_button(
                    "📥 Download CSV Report",
                    data=csv_bytes,
                    file_name=f"railway_report_{date.today().isoformat()}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    type="primary",
                )
            with d2:
                if pdf_bytes:
                    st.download_button(
                        "📄 Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"railway_report_{date.today().isoformat()}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                else:
                    st.caption("Install fpdf2 to enable PDF report downloads.")
