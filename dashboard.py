"""
Aegis Industrial AI | Command Center
A Streamlit port of the Google Stitch HTML/Tailwind predictive-maintenance dashboard.

Run with:
    pip install streamlit pandas numpy plotly --break-system-packages
    streamlit run aegis_dashboard.py
"""

import time
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Aegis Industrial AI | Command Center",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# THEME / CSS  (dark glass-morphism, matching the original Tailwind palette)
# --------------------------------------------------------------------------
PRIMARY = "#adc6ff"
PRIMARY_CONTAINER = "#4d8eff"
BACKGROUND = "#10131a"
SURFACE_CONTAINER = "#1d2027"
SURFACE_CONTAINER_HIGH = "#272a31"
ON_SURFACE = "#e1e2ec"
ON_SURFACE_VARIANT = "#c2c6d6"
OUTLINE_VARIANT = "#424754"
GREEN = "#4ade80"
YELLOW = "#facc15"
RED = "#f87171"
ERROR = "#ffb4ab"
ERROR_CONTAINER = "#93000a"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
        background-color: {BACKGROUND};
        color: {ON_SURFACE};
    }}
    .stApp {{
        background-color: {BACKGROUND};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {SURFACE_CONTAINER};
        border-right: 1px solid {OUTLINE_VARIANT}33;
    }}
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }}
    .mono {{
        font-family: 'JetBrains Mono', monospace;
    }}
    .glass-card {{
        background: rgba(30, 41, 59, 0.55);
        backdrop-filter: blur(12px);
        border: 0.5px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 20px;
        position: relative;
        overflow: hidden;
        height: 100%;
    }}
    .glass-card::before {{
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
    }}
    .card-healthy::before {{ background: {GREEN}; }}
    .card-warning::before {{ background: {YELLOW}; }}
    .card-critical::before {{ background: {RED}; }}

    .label-caps {{
        font-size: 11px;
        letter-spacing: 0.05em;
        font-weight: 700;
        text-transform: uppercase;
        color: {ON_SURFACE_VARIANT};
    }}
    .metric-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 40px;
        font-weight: 700;
        color: {ON_SURFACE};
        line-height: 1.1;
    }}
    .metric-unit {{
        font-size: 18px;
        color: {ON_SURFACE_VARIANT};
        font-weight: 500;
    }}
    .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }}
    .dot {{
        width: 9px; height: 9px;
        border-radius: 50%;
        display: inline-block;
    }}
    .dot-green {{ background: {GREEN}; box-shadow: 0 0 8px {GREEN}99; }}
    .dot-yellow {{ background: {YELLOW}; box-shadow: 0 0 8px {YELLOW}99; animation: pulse 1.5s infinite; }}
    .dot-red {{ background: {RED}; box-shadow: 0 0 8px {RED}99; animation: pulse 1.5s infinite; }}
    @keyframes pulse {{
        0% {{ opacity: 1; }}
        50% {{ opacity: 0.4; }}
        100% {{ opacity: 1; }}
    }}

    .critical-banner {{
        background: linear-gradient(90deg, rgba(147,0,10,0.35), rgba(147,0,10,0.15));
        border: 1px solid {ERROR}66;
        border-left: 5px solid {RED};
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        gap: 16px;
        animation: bannerGlow 2s ease-in-out infinite;
    }}
    @keyframes bannerGlow {{
        0% {{ box-shadow: 0 0 6px rgba(248,113,113,0.15); }}
        50% {{ box-shadow: 0 0 22px rgba(248,113,113,0.45); }}
        100% {{ box-shadow: 0 0 6px rgba(248,113,113,0.15); }}
    }}
    .critical-banner .icon {{
        font-size: 28px;
    }}
    .critical-banner .title {{
        font-weight: 700;
        color: {ERROR};
        font-size: 15px;
    }}
    .critical-banner .subtitle {{
        color: {ON_SURFACE_VARIANT};
        font-size: 13px;
        margin-top: 2px;
    }}

    .insight-card {{
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 12px;
        position: relative;
        border: 1px solid;
    }}
    .insight-critical {{
        background: rgba(147,0,10,0.15);
        border-color: {RED}44;
    }}
    .insight-opt {{
        background: rgba(77,142,255,0.08);
        border-color: {PRIMARY_CONTAINER}44;
    }}
    .insight-info {{
        background: {SURFACE_CONTAINER_HIGH}88;
        border-color: {OUTLINE_VARIANT}44;
    }}
    .insight-title {{
        font-weight: 700;
        font-size: 13px;
        color: {ON_SURFACE};
    }}
    .insight-body {{
        font-size: 12px;
        color: {ON_SURFACE_VARIANT};
        margin-top: 4px;
        line-height: 1.5;
    }}

    thead tr th {{
        font-size: 10px !important;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: {ON_SURFACE_VARIANT} !important;
    }}

    /* Streamlit metric widget cleanup */
    div[data-testid="stMetric"] {{
        background: transparent;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# SYNTHETIC DATA GENERATION
# --------------------------------------------------------------------------
MACHINES = [
    {"id": "TRB-007", "name": "Turbine Unit 7", "type": "Turbine"},
    {"id": "MTR-992-B", "name": "Drive Motor 992-B", "type": "Motor"},
    {"id": "BRG-120-X", "name": "Main Bearing 120-X", "type": "Bearing"},
    {"id": "LUB-001-C", "name": "Lubrication Skid 001-C", "type": "Lubrication"},
    {"id": "CMP-441-A", "name": "Compressor 441-A", "type": "Compressor"},
]


def _seeded_rng(key: str):
    """Deterministic-per-run RNG seeded off machine id + refresh counter."""
    seed = abs(hash((key, st.session_state.get("tick", 0)))) % (2**32)
    return np.random.default_rng(seed)


@st.cache_data(ttl=3600)
def generate_history(machine_id: str, days: int = 30, points_per_day: int = 4):
    """Synthetic RUL / sensor history for the trend chart."""
    rng = np.random.default_rng(abs(hash(machine_id)) % (2**32))
    n = days * points_per_day
    dates = [datetime.now() - timedelta(hours=6 * (n - i)) for i in range(n)]

    # RUL trends downward with noise; some machines degrade faster
    base_decay = rng.uniform(0.15, 0.55)
    rul = 100 - np.cumsum(rng.normal(base_decay, 0.35, n)).clip(min=0)
    rul = np.clip(rul, 0, 100)

    return pd.DataFrame({"timestamp": dates, "rul_pct": rul})


def generate_live_reading(machine: dict, tick: int):
    """Synthetic live sensor snapshot for a machine, drifting slightly each tick."""
    rng = np.random.default_rng((abs(hash(machine["id"])) + tick) % (2**32))

    base_temp = {"Turbine": 102, "Motor": 78, "Bearing": 65, "Lubrication": 45, "Compressor": 88}[machine["type"]]
    base_vib = {"Turbine": 2.8, "Motor": 1.9, "Bearing": 4.2, "Lubrication": 0.8, "Compressor": 2.1}[machine["type"]]
    base_pressure = {"Turbine": 12.4, "Motor": 3.1, "Bearing": 1.2, "Lubrication": 2.4, "Compressor": 9.8}[machine["type"]]

    temp = base_temp + rng.normal(0, 3.5)
    vib = max(0.1, base_vib + rng.normal(0, 0.9))
    pressure = max(0.1, base_pressure + rng.normal(0, 0.6))

    # Failure risk score derived from a weighted combo of normalized sensor stress
    temp_stress = np.clip((temp - base_temp) / (base_temp * 0.25), 0, 1)
    vib_stress = np.clip((vib - base_vib) / (base_vib * 1.2), 0, 1)
    pressure_stress = np.clip(abs(pressure - base_pressure) / (base_pressure * 0.6), 0, 1)

    risk = (0.45 * temp_stress + 0.4 * vib_stress + 0.15 * pressure_stress) * 100
    risk = float(np.clip(risk + rng.uniform(-5, 5), 0, 100))

    # Force at least one machine to occasionally spike into critical territory
    # so the demo reliably shows the red banner behavior.
    if machine["id"] == "MTR-992-B" and tick % 3 == 0:
        risk = float(np.clip(risk + rng.uniform(35, 55), 0, 100))

    return {
        "temperature": round(temp, 1),
        "vibration": round(vib, 2),
        "pressure": round(pressure, 2),
        "risk": round(risk, 1),
    }


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a standard 6-digit hex color to an rgba() string.

    Plotly's color parser rejects 8-digit hex (hex + alpha) codes, so any
    color with transparency that gets passed into a Plotly figure must be
    expressed as rgba(...) instead of e.g. '#facc1522'.
    """
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def status_from_value(value, warn_thresh, crit_thresh, inverse=False):
    if inverse:
        if value <= crit_thresh:
            return "critical"
        elif value <= warn_thresh:
            return "warning"
        return "healthy"
    if value >= crit_thresh:
        return "critical"
    elif value >= warn_thresh:
        return "warning"
    return "healthy"


STATUS_DOT = {"healthy": "dot-green", "warning": "dot-yellow", "critical": "dot-red"}
STATUS_TEXT_COLOR = {"healthy": GREEN, "warning": YELLOW, "critical": RED}
STATUS_CARD_CLASS = {"healthy": "card-healthy", "warning": "card-warning", "critical": "card-critical"}

# --------------------------------------------------------------------------
# SESSION STATE / AUTO-REFRESH TICK
# --------------------------------------------------------------------------
if "tick" not in st.session_state:
    st.session_state.tick = 0

# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"<h2 style='color:{PRIMARY}; margin-bottom:0;'>Command Center</h2>"
        f"<p class='label-caps' style='margin-top:4px;'>All Systems Nominal</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    nav = st.radio(
        "Navigate",
        ["Dashboard", "Machinery", "Analytics", "Alerts", "Settings"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    selected_machine_id = st.selectbox(
        "Focus Asset",
        options=[m["id"] for m in MACHINES],
        format_func=lambda mid: next(m["name"] for m in MACHINES if m["id"] == mid),
    )

    auto_refresh = st.toggle("Live telemetry (auto-refresh)", value=False)
    refresh_secs = st.slider("Refresh interval (s)", 2, 15, 4, disabled=not auto_refresh)

    if st.button("🔄 Manual Refresh", use_container_width=True):
        st.session_state.tick += 1
        st.rerun()

    st.markdown("---")
    if st.button("📄 Generate Report", use_container_width=True, type="primary"):
        st.toast("Report generation queued — this is a synthetic demo action.", icon="📄")

# --------------------------------------------------------------------------
# TOP HEADER
# --------------------------------------------------------------------------
header_l, header_r = st.columns([3, 1])
with header_l:
    st.markdown(f"<h1 style='color:{PRIMARY}; margin-bottom:0;'>⚙️ Aegis Industrial AI</h1>", unsafe_allow_html=True)
    st.caption(f"Predictive Maintenance Command Center · {datetime.now().strftime('%b %d, %Y — %H:%M:%S')}")
with header_r:
    st.markdown(
        f"<div style='text-align:right; padding-top:10px;'>"
        f"<span class='label-caps'>Live tick:</span> <span class='mono'>#{st.session_state.tick}</span></div>",
        unsafe_allow_html=True,
    )

# Compute live readings for ALL machines (used for banner + table + cards)
live_data = {m["id"]: generate_live_reading(m, st.session_state.tick) for m in MACHINES}

# --------------------------------------------------------------------------
# CRITICAL RISK BANNER (Failure Risk Score > 85%)
# --------------------------------------------------------------------------
critical_machines = [
    (m, live_data[m["id"]]) for m in MACHINES if live_data[m["id"]]["risk"] > 85
]

if critical_machines:
    names = ", ".join(f"{m['name']} ({d['risk']:.1f}%)" for m, d in critical_machines)
    st.markdown(
        f"""
        <div class="critical-banner">
            <div class="icon">🚨</div>
            <div>
                <div class="title">CRITICAL: Failure Risk Threshold Exceeded (&gt;85%)</div>
                <div class="subtitle">{names} — Immediate inspection or emergency maintenance recommended.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# HERO METRIC CARDS (for the selected/focus machine)
# --------------------------------------------------------------------------
focus_machine = next(m for m in MACHINES if m["id"] == selected_machine_id)
focus_reading = live_data[selected_machine_id]

temp_status = status_from_value(focus_reading["temperature"], warn_thresh=95, crit_thresh=110)
vib_status = status_from_value(focus_reading["vibration"], warn_thresh=3.5, crit_thresh=5.0)
pressure_status = status_from_value(focus_reading["pressure"], warn_thresh=15, crit_thresh=18)
risk_status = status_from_value(focus_reading["risk"], warn_thresh=60, crit_thresh=85)

st.markdown(f"##### {focus_machine['name']} <span class='label-caps'>· {focus_machine['id']}</span>", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)


def render_metric_card(col, label, value, unit, status, sparkline_seed):
    rng = np.random.default_rng(sparkline_seed)
    y = np.cumsum(rng.normal(0, 1, 20))
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=y, mode="lines", line=dict(color=STATUS_TEXT_COLOR[status], width=2), fill="tozeroy",
                              fillcolor=hex_to_rgba(STATUS_TEXT_COLOR[status], 0.13)))
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0), height=60,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False), yaxis=dict(visible=False), showlegend=False,
    )
    with col:
        st.markdown(
            f"""
            <div class="glass-card {STATUS_CARD_CLASS[status]}">
                <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                    <div>
                        <div class="label-caps">{label}</div>
                        <div class="metric-value">{value}<span class="metric-unit">{unit}</span></div>
                    </div>
                    <div class="status-pill">
                        <span class="dot {STATUS_DOT[status]}"></span>
                        <span style="color:{STATUS_TEXT_COLOR[status]};">{status.capitalize()}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=f"spark_{label}_{sparkline_seed}")


render_metric_card(c1, "Temperature", focus_reading["temperature"], "°C", temp_status, st.session_state.tick + 1)
render_metric_card(c2, "Vibration", focus_reading["vibration"], "mm/s", vib_status, st.session_state.tick + 2)
render_metric_card(c3, "Pressure", focus_reading["pressure"], "bar", pressure_status, st.session_state.tick + 3)
render_metric_card(c4, "Failure Risk", focus_reading["risk"], "%", risk_status, st.session_state.tick + 4)

st.markdown("<br>", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# CENTRAL GRID: RUL TREND CHART + AI INSIGHTS PANEL
# --------------------------------------------------------------------------
col_chart, col_insights = st.columns([2, 1])

with col_chart:
    st.markdown(
        f"""
        <div class="glass-card">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <div>
                    <div style="font-weight:600; font-size:16px;">Remaining Useful Life (RUL) Trend</div>
                    <div class="label-caps">{focus_machine['name']} · Lifecycle Monitoring</div>
                </div>
            </div>
        """,
        unsafe_allow_html=True,
    )

    hist = generate_history(selected_machine_id)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist["timestamp"], y=hist["rul_pct"],
            mode="lines", line=dict(color=PRIMARY_CONTAINER, width=2.5),
            name="RUL %", fill="tozeroy", fillcolor="rgba(77,142,255,0.08)",
        )
    )
    fig.add_hline(
        y=15, line_dash="dash", line_color=RED,
        annotation_text="CRITICAL THRESHOLD", annotation_font_color=RED,
        annotation_position="top left",
    )
    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=ON_SURFACE_VARIANT, size=11),
        xaxis=dict(showgrid=True, gridcolor=hex_to_rgba(OUTLINE_VARIANT, 0.2)),
        yaxis=dict(showgrid=True, gridcolor=hex_to_rgba(OUTLINE_VARIANT, 0.2), title="RUL (%)", range=[0, 100]),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)

with col_insights:
    st.markdown(
        f"""
        <div class="glass-card" style="height:auto;">
            <div style="font-weight:600; font-size:16px; margin-bottom:12px;">✨ AI Insights</div>
        """,
        unsafe_allow_html=True,
    )

    if focus_reading["risk"] > 85:
        st.markdown(
            f"""
            <div class="insight-card insight-critical">
                <div class="insight-title" style="color:{ERROR};">⚠ Predicted failure within 48h</div>
                <div class="insight-body">{focus_machine['name']} showing thermal &amp; vibration signatures
                consistent with end-of-life wear patterns. Failure risk at {focus_reading['risk']:.1f}%.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif focus_reading["risk"] > 60:
        st.markdown(
            f"""
            <div class="insight-card insight-critical" style="border-color:{YELLOW}44; background:rgba(234,179,8,0.08);">
                <div class="insight-title" style="color:{YELLOW};">⚠ Elevated risk trend detected</div>
                <div class="insight-body">{focus_machine['name']} risk score climbing ({focus_reading['risk']:.1f}%).
                Recommend scheduling inspection within the next maintenance window.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="insight-card insight-opt">
            <div class="insight-title">💡 Optimization Suggestion</div>
            <div class="insight-body">Reduce operating RPM by 5% to extend component life by
            approximately {random.Random(selected_machine_id).randint(60, 150)} operating hours.</div>
        </div>
        <div class="insight-card insight-info">
            <div class="insight-title">🕓 Model Retraining Complete</div>
            <div class="insight-body">Prediction accuracy improved by 2.4% for rotary assets in the last cycle.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# CRITICAL ALERT CENTER (all machines, table)
# --------------------------------------------------------------------------
st.markdown(f"<div style='font-weight:600; font-size:16px; margin-bottom:8px;'>🛠️ Critical Alert Center — All Assets</div>", unsafe_allow_html=True)

rows = []
for m in MACHINES:
    d = live_data[m["id"]]
    status = status_from_value(d["risk"], warn_thresh=60, crit_thresh=85)
    rows.append(
        {
            "Asset ID": m["id"],
            "Name": m["name"],
            "Temp (°C)": d["temperature"],
            "Vibration (mm/s)": d["vibration"],
            "Pressure (bar)": d["pressure"],
            "Failure Risk (%)": d["risk"],
            "Status": status.upper(),
            "Timestamp": datetime.now().strftime("%I:%M:%S %p"),
        }
    )

df = pd.DataFrame(rows).sort_values("Failure Risk (%)", ascending=False).reset_index(drop=True)


def highlight_status(row):
    color_map = {"CRITICAL": f"background-color: rgba(147,0,10,0.35); color: {ERROR};",
                 "WARNING": f"background-color: rgba(234,179,8,0.18); color: {YELLOW};",
                 "HEALTHY": f"background-color: rgba(74,222,128,0.12); color: {GREEN};"}
    style = color_map.get(row["Status"], "")
    return [style] * len(row)


st.dataframe(
    df.style.apply(highlight_status, axis=1).format({"Temp (°C)": "{:.1f}", "Vibration (mm/s)": "{:.2f}",
                                                       "Pressure (bar)": "{:.2f}", "Failure Risk (%)": "{:.1f}"}),
    use_container_width=True,
    hide_index=True,
)

summary_c1, summary_c2, summary_c3 = st.columns(3)
summary_c1.metric("🔴 Critical Assets", int((df["Status"] == "CRITICAL").sum()))
summary_c2.metric("🟡 Warning Assets", int((df["Status"] == "WARNING").sum()))
summary_c3.metric("🟢 Healthy Assets", int((df["Status"] == "HEALTHY").sum()))

# --------------------------------------------------------------------------
# AUTO REFRESH LOOP
# --------------------------------------------------------------------------
if auto_refresh:
    time.sleep(refresh_secs)
    st.session_state.tick += 1
    st.rerun()
