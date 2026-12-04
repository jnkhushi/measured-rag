"""Theme and styling for the Measured RAG Streamlit app."""

from __future__ import annotations

from typing import Any

import altair as alt
import streamlit as st

APP_TITLE = "MEASURED RAG"
APP_SUBTITLE = "Retrieval Intelligence & Benchmarking Platform"

PALETTE = {
    "bg": "#090D0B",
    "bg2": "#101713",
    "surface": "#151E19",
    "elevated": "#1B2821",
    "border": "#293A30",
    "border_strong": "#334A3D",
    "text": "#F0F5F1",
    "muted": "#9BAAA0",
    "accent": "#35C98A",
    "accent2": "#75E0B0",
    "accent_soft": "rgba(53, 201, 138, 0.14)",
    "success": "#35C98A",
    "warn": "#F59E0B",
    "danger": "#EF4444",
}

STRATEGY_COLORS = ["#35C98A", "#75E0B0", "#2AAE9A"]
LATENCY_COLORS = ["#35C98A", "#75E0B0", "#9BAAA0"]


def inject_theme() -> None:
    """Inject minimal premium dark UI system (flat surfaces, restrained accents)."""
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root {{
  --mr-bg: {PALETTE["bg"]};
  --mr-bg2: {PALETTE["bg2"]};
  --mr-surface: {PALETTE["surface"]};
  --mr-elevated: {PALETTE["elevated"]};
  --mr-border: {PALETTE["border"]};
  --mr-border-strong: {PALETTE["border_strong"]};
  --mr-text: {PALETTE["text"]};
  --mr-muted: {PALETTE["muted"]};
  --mr-accent: {PALETTE["accent"]};
  --mr-accent2: {PALETTE["accent2"]};
  --mr-accent-soft: {PALETTE["accent_soft"]};
  --mr-success: {PALETTE["success"]};
  --mr-warn: {PALETTE["warn"]};
  --mr-danger: {PALETTE["danger"]};
  --mr-radius: 8px;
}}
html, body, [class*="css"] {{
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: var(--mr-text);
}}
.stApp {{
  background: var(--mr-bg);
  color: var(--mr-text);
}}
header[data-testid="stHeader"] {{
  background: transparent;
}}
.block-container {{
  padding-top: 1.1rem;
  padding-bottom: 2rem;
  max-width: 1320px;
}}
section[data-testid="stSidebar"] {{
  background: var(--mr-bg2);
  border-right: 1px solid var(--mr-border);
}}
section[data-testid="stSidebar"] > div {{
  padding-top: 1rem;
}}
section[data-testid="stSidebar"] .block-container {{
  padding-top: 0.5rem;
}}
.mr-app-title {{
  font-size: 0.92rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  color: #F3F4F6;
  margin: 0;
}}
.mr-app-sub {{
  font-size: 0.78rem;
  color: var(--mr-muted);
  margin-top: 0.15rem;
  line-height: 1.35;
}}
.mr-page-header {{
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 1rem;
  padding: 0 0 0.85rem 0;
  margin-bottom: 1rem;
  border-bottom: 1px solid var(--mr-border);
}}
.mr-page-title {{
  font-size: 1.15rem;
  font-weight: 600;
  letter-spacing: 0.01em;
  margin: 0;
  color: #F3F4F6;
}}
.mr-page-kicker {{
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--mr-muted);
  margin-bottom: 0.2rem;
}}
.mr-section-title {{
  font-size: 0.78rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--mr-muted);
  margin: 1.1rem 0 0.55rem 0;
}}
.mr-surface {{
  background: var(--mr-surface);
  border: 1px solid var(--mr-border);
  border-radius: var(--mr-radius);
  padding: 0.85rem 1rem;
}}
.mr-surface-elev {{
  background: var(--mr-elevated);
  border: 1px solid var(--mr-border);
  border-radius: var(--mr-radius);
  padding: 0.85rem 1rem;
}}
.mr-kpi-label {{
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--mr-muted);
  margin-bottom: 0.2rem;
}}
.mr-kpi-value {{
  font-size: 1.35rem;
  font-weight: 600;
  color: #F9FAFB;
  line-height: 1.15;
}}
.mr-kpi-note {{
  font-size: 0.78rem;
  color: var(--mr-muted);
  margin-top: 0.2rem;
}}
.mr-pill {{
  display: inline-flex;
  align-items: center;
  padding: 0.16rem 0.5rem;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 500;
  border: 1px solid var(--mr-border);
  color: var(--mr-text);
}}
.mr-pill.ok {{ background: rgba(34,197,94,0.12); border-color: rgba(34,197,94,0.22); color: #BBF7D0; }}
.mr-pill.warn {{ background: rgba(245,158,11,0.12); border-color: rgba(245,158,11,0.22); color: #FDE68A; }}
.mr-pill.bad {{ background: rgba(239,68,68,0.12); border-color: rgba(239,68,68,0.22); color: #FECACA; }}
.mr-pill.neutral {{ background: var(--mr-accent-soft); border-color: rgba(53,201,138,0.28); color: #D7FBEA; }}
.mr-muted {{ color: var(--mr-muted); }}
.mr-divider {{ height: 1px; background: var(--mr-border); margin: 0.75rem 0; }}

/* Streamlit component refinements */
div[data-testid="stMetric"] {{
  background: var(--mr-surface);
  border: 1px solid var(--mr-border);
  border-radius: var(--mr-radius);
  padding: 0.55rem 0.75rem;
}}
div[data-testid="stMetric"] label {{
  color: var(--mr-muted) !important;
  font-size: 0.72rem !important;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
  color: #F9FAFB;
  font-size: 1.25rem;
  font-weight: 600;
}}
div[data-testid="stMetric"] [data-testid="stMetricDelta"] {{
  font-size: 0.75rem;
}}
.stButton > button {{
  background: var(--mr-accent);
  color: #fff;
  border: 1px solid rgba(53,201,138,0.45);
  border-radius: 6px;
  padding: 0.38rem 0.8rem;
  font-weight: 500;
  font-size: 0.85rem;
}}
.stButton > button:hover {{
  background: #2DB57B;
  border-color: rgba(117,224,176,0.45);
}}
.stButton > button:focus {{
  box-shadow: 0 0 0 2px rgba(53,201,138,0.22);
}}
.stDownloadButton > button {{
  background: var(--mr-surface);
  color: var(--mr-text);
  border: 1px solid var(--mr-border-strong);
  border-radius: 6px;
  font-size: 0.82rem;
}}
.stDownloadButton > button:hover {{
  background: var(--mr-elevated);
  border-color: rgba(53,201,138,0.35);
}}
div[data-baseweb="select"] > div,
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {{
  background-color: var(--mr-surface) !important;
  color: var(--mr-text) !important;
  border: 1px solid var(--mr-border-strong) !important;
  border-radius: 6px !important;
}}
.stTextArea textarea {{ font-size: 0.92rem; }}
div[data-baseweb="select"] > div:focus-within,
.stTextInput input:focus,
.stNumberInput input:focus,
.stTextArea textarea:focus {{
  border-color: rgba(53,201,138,0.55) !important;
  box-shadow: 0 0 0 1px rgba(53,201,138,0.22) !important;
}}
div[data-testid="stExpander"] {{
  background: var(--mr-surface);
  border: 1px solid var(--mr-border);
  border-radius: var(--mr-radius);
}}
div[data-testid="stExpander"] details summary p {{
  font-size: 0.88rem;
  color: var(--mr-text);
}}
div[data-testid="stDataFrame"] {{
  border: 1px solid var(--mr-border);
  border-radius: var(--mr-radius);
  overflow: hidden;
}}
div[data-testid="stAlert"] {{
  border-radius: var(--mr-radius);
}}
.stRadio [role="radiogroup"] label {{
  padding: 0.2rem 0;
}}
hr {{ border-color: var(--mr-border); margin: 0.8rem 0; }}
code {{ color: #CFF7E6; background: rgba(53,201,138,0.12); border-radius: 4px; padding: 0.1rem 0.3rem; }}
.small-note {{ font-size: 0.8rem; color: var(--mr-muted); }}
.mr-kv {{
  display: grid;
  grid-template-columns: 140px 1fr;
  gap: 0.25rem 0.75rem;
  font-size: 0.84rem;
}}
.mr-kv .k {{ color: var(--mr-muted); }}
.mr-kv .v {{ color: var(--mr-text); word-break: break-word; }}
@media (max-width: 900px) {{
  .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
  .mr-kv {{ grid-template-columns: 1fr; }}
}}
</style>
""",
        unsafe_allow_html=True,
    )


def render_app_header(page_title: str | None = None) -> None:
    if page_title:
        st.markdown(
            f"""
<div class="mr-page-header">
  <div>
    <div class="mr-page-kicker">{APP_TITLE}</div>
    <div class="mr-page-title">{page_title}</div>
  </div>
  <div class="mr-muted" style="font-size:0.8rem;">{APP_SUBTITLE}</div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
<div class="mr-page-header">
  <div>
    <div class="mr-page-kicker">{APP_SUBTITLE}</div>
    <div class="mr-page-title">{APP_TITLE}</div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )


def section_title(text: str) -> None:
    st.markdown(f'<div class="mr-section-title">{text}</div>', unsafe_allow_html=True)


def status_pill(label: str, tone: str = "neutral") -> str:
    tone = tone if tone in {"ok", "warn", "bad", "neutral"} else "neutral"
    return f'<span class="mr-pill {tone}">{label}</span>'


def fmt_metric(value: Any, decimals: int = 3) -> str:
    if value is None or value == "" or value == "None":
        return "—"
    try:
        return f"{float(value):.{decimals}f}"
    except Exception:
        return str(value)


def configure_altair_chart(chart: alt.Chart) -> alt.Chart:
    """Apply consistent dark, minimal styling to Altair charts."""
    themed = chart.properties(background="transparent").configure_view(
        strokeOpacity=0, fill=PALETTE["surface"]
    ).configure_axis(
        gridColor="rgba(148,163,184,0.10)",
        domainColor="rgba(148,163,184,0.18)",
        tickColor="rgba(148,163,184,0.18)",
        labelColor=PALETTE["muted"],
        titleColor="#C9D6CE",
        labelFontSize=11,
        titleFontSize=11,
        titlePadding=8,
    ).configure_title(
        color=PALETTE["text"],
        fontSize=12,
        fontWeight=600,
        anchor="start",
        offset=6,
    ).configure_legend(
        labelColor="#CBD5E1",
        titleColor=PALETTE["muted"],
        labelFontSize=11,
        titleFontSize=11,
        orient="bottom",
        direction="horizontal",
    ).configure_bar(
        cornerRadiusTopLeft=3,
        cornerRadiusTopRight=3,
    )
    return themed

