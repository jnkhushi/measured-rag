"""Design system for the Measured RAG Streamlit app.

One place for colour tokens, typography, the global stylesheet, small HTML
components (page header, KPI cards, chips, key-value grids, empty states) and
the shared Altair chart theme. Pages compose these instead of styling inline.

Every dynamic value placed into HTML here is escaped with ``html.escape``.
Visitor-derived text (public PDF page) is never passed to these helpers; that
page renders it with ``st.text``/``st.code`` only.
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Sequence
from typing import Any

import altair as alt
import streamlit as st

APP_TITLE = "MEASURED RAG"
APP_NAME = "Measured RAG"
APP_SUBTITLE = "Retrieval Intelligence & Benchmarking Platform"

PALETTE = {
    "bg": "#0B0D14",
    "bg2": "#0E1019",
    "surface": "#12151F",
    "elevated": "#171B27",
    "hover": "#1C2130",
    "border": "#222736",
    "border_strong": "#2E3446",
    "text": "#E8E9F0",
    "text_strong": "#F5F5FA",
    "muted": "#8C91A6",
    "subtle": "#626881",
    "accent": "#7959ED",
    "accent_hover": "#8B6FF1",
    "accent2": "#B9A9F7",
    "lavender": "#CFC5FA",
    "accent_soft": "rgba(121, 89, 237, 0.14)",
    "accent_line": "rgba(121, 89, 237, 0.42)",
    "success": "#43B98E",
    "warn": "#E3A857",
    "danger": "#E56A72",
    "info": "#6FA8DC",
}

# Categorical series: violet, lavender, cool blue (distinct in hue and lightness).
STRATEGY_COLORS = ["#7959ED", "#B9A9F7", "#5FA8D3"]
LATENCY_COLORS = ["#7959ED", "#B9A9F7", "#626881"]

FONT_STACK = '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'
MONO_STACK = '"JetBrains Mono", "SFMono-Regular", Consolas, "Liberation Mono", monospace'


def esc(value: Any) -> str:
    """HTML-escape any value for use inside component markup."""
    return html.escape("" if value is None else str(value), quote=True)


def _css() -> str:
    p = PALETTE
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
:root {{
  --mr-bg: {p["bg"]};
  --mr-bg2: {p["bg2"]};
  --mr-surface: {p["surface"]};
  --mr-elevated: {p["elevated"]};
  --mr-hover: {p["hover"]};
  --mr-border: {p["border"]};
  --mr-border-strong: {p["border_strong"]};
  --mr-text: {p["text"]};
  --mr-text-strong: {p["text_strong"]};
  --mr-muted: {p["muted"]};
  --mr-subtle: {p["subtle"]};
  --mr-accent: {p["accent"]};
  --mr-accent-hover: {p["accent_hover"]};
  --mr-accent2: {p["accent2"]};
  --mr-lavender: {p["lavender"]};
  --mr-accent-soft: {p["accent_soft"]};
  --mr-accent-line: {p["accent_line"]};
  --mr-success: {p["success"]};
  --mr-warn: {p["warn"]};
  --mr-danger: {p["danger"]};
  --mr-info: {p["info"]};
  --mr-radius: 10px;
  --mr-radius-sm: 7px;
  --mr-shadow: 0 1px 0 rgba(255,255,255,0.02) inset, 0 8px 24px -16px rgba(0,0,0,0.6);
  --mr-font: {FONT_STACK};
  --mr-mono: {MONO_STACK};
}}

/* ---------- base ---------- */
html, body, .stApp, [class*="css"], button, input, textarea, select {{
  font-family: var(--mr-font);
}}
.stApp {{
  background:
    radial-gradient(1200px 420px at 70% -180px, rgba(121,89,237,0.10), transparent 70%),
    var(--mr-bg);
  color: var(--mr-text);
}}
header[data-testid="stHeader"] {{ background: rgba(11,13,20,0.92); border-bottom: 1px solid rgba(34,39,54,0.6); }}
[data-testid="stAppDeployButton"] {{ display: none; }}
[data-testid="stToolbar"] {{ right: 1rem; }}
.block-container, [data-testid="stMainBlockContainer"] {{
  padding-top: 3.9rem;
  padding-bottom: 3.5rem;
  padding-left: 2.4rem;
  padding-right: 2.4rem;
  max-width: 1240px;
}}
p, li {{ color: var(--mr-text); line-height: 1.6; }}
a {{ color: var(--mr-accent2); text-decoration: none; }}
a:hover {{ color: var(--mr-lavender); text-decoration: underline; }}
h1, h2, h3, h4 {{ color: var(--mr-text-strong); letter-spacing: -0.01em; }}
hr {{ border-color: var(--mr-border); margin: 1rem 0; }}
code {{
  font-family: var(--mr-mono);
  font-size: 0.82em;
  color: var(--mr-lavender);
  background: rgba(121,89,237,0.10);
  border: 1px solid rgba(121,89,237,0.16);
  border-radius: 5px;
  padding: 0.08rem 0.35rem;
}}
[data-testid="stCaptionContainer"], .stCaption, small {{
  color: var(--mr-muted) !important;
  font-size: 0.8rem;
  line-height: 1.5;
}}
div[data-testid="stVerticalBlock"] {{ gap: 0.85rem; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{
  background: var(--mr-bg2);
  border-right: 1px solid var(--mr-border);
  width: 264px !important;
  min-width: 264px !important;
}}
section[data-testid="stSidebar"] > div {{ padding-top: 0.4rem; }}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{ padding: 0 0.35rem; }}
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {{ gap: 0.55rem; }}
.mr-brand {{
  display: flex; align-items: center; gap: 0.65rem;
  padding: 0.35rem 0.25rem 0.9rem 0.25rem;
}}
.mr-brand-mark {{
  width: 30px; height: 30px; border-radius: 8px; flex: none;
  background: linear-gradient(140deg, #8B6FF1 0%, #6545D8 100%);
  box-shadow: 0 0 0 1px rgba(255,255,255,0.08) inset, 0 6px 16px -6px rgba(121,89,237,0.7);
  display: grid; place-items: center;
  color: #fff; font-weight: 700; font-size: 0.82rem; letter-spacing: -0.02em;
}}
.mr-brand-name {{ color: var(--mr-text-strong); font-weight: 650; font-size: 0.95rem; line-height: 1.2; }}
.mr-brand-sub {{ color: var(--mr-subtle); font-size: 0.72rem; line-height: 1.3; }}
.mr-nav-label {{
  color: var(--mr-subtle); font-size: 0.68rem; font-weight: 600;
  letter-spacing: 0.09em; text-transform: uppercase;
  padding: 0.2rem 0.5rem 0.1rem 0.5rem;
}}
/* navigation radio rendered as a list of nav items (Streamlit 1.67 radio DOM) */
section[data-testid="stSidebar"] .stElementContainer:has(.stRadio),
section[data-testid="stSidebar"] .stRadio, section[data-testid="stSidebar"] .stRadioGroup {{ width: 100% !important; }}
section[data-testid="stSidebar"] .stRadioGroup {{ align-items: stretch !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 2px; width: 100%; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > div {{ width: 100%; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
  display: flex; width: 100%; margin: 0;
  padding: 0.44rem 0.6rem; border-radius: 7px;
  border: 1px solid transparent;
  color: var(--mr-muted);
  transition: background 120ms ease, color 120ms ease;
  cursor: pointer;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div {{ gap: 0; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{
  font-size: 0.86rem; font-weight: 500; color: inherit; white-space: nowrap; margin: 0;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{
  background: var(--mr-hover); color: var(--mr-text);
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {{
  background: var(--mr-accent-soft);
  border-color: rgba(121,89,237,0.28);
  color: var(--mr-text-strong);
}}.mr-side-card {{
  background: var(--mr-surface);
  border: 1px solid var(--mr-border);
  border-radius: var(--mr-radius);
  padding: 0.75rem 0.8rem;
}}
.mr-side-row {{
  display: flex; justify-content: space-between; align-items: baseline; gap: 0.5rem;
  font-size: 0.78rem; padding: 0.16rem 0;
}}
.mr-side-row .k {{ color: var(--mr-subtle); }}
.mr-side-row .v {{ color: var(--mr-text); font-variant-numeric: tabular-nums; text-align: right;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 62%; }}
.mr-side-note {{ color: var(--mr-subtle); font-size: 0.74rem; line-height: 1.5; padding: 0 0.25rem; }}

/* ---------- page header ---------- */
.mr-header {{
  display: flex; align-items: flex-end; justify-content: space-between; gap: 1.5rem;
  padding-bottom: 1.15rem; margin-bottom: 0.6rem;
  border-bottom: 1px solid var(--mr-border);
}}
.mr-crumb {{
  color: var(--mr-subtle); font-size: 0.74rem; font-weight: 500;
  letter-spacing: 0.04em; margin-bottom: 0.4rem;
}}
.mr-crumb b {{ color: var(--mr-accent2); font-weight: 600; }}
.mr-title {{
  color: var(--mr-text-strong); font-size: 1.65rem; font-weight: 650;
  letter-spacing: -0.022em; line-height: 1.15; margin: 0;
}}
.mr-desc {{ color: var(--mr-muted); font-size: 0.9rem; margin-top: 0.45rem; max-width: 760px; line-height: 1.55; }}
.mr-header-aside {{ display: flex; gap: 0.4rem; flex-wrap: wrap; justify-content: flex-end; }}

/* ---------- section titles ---------- */
.mr-section {{
  display: flex; align-items: baseline; justify-content: space-between; gap: 1rem;
  margin: 1.4rem 0 0.15rem 0;
}}
.mr-section-title {{
  color: var(--mr-text-strong); font-size: 0.98rem; font-weight: 600; letter-spacing: -0.005em;
}}
.mr-section-hint {{ color: var(--mr-subtle); font-size: 0.78rem; }}

/* ---------- cards and KPIs ---------- */
.mr-card {{
  background: var(--mr-surface);
  border: 1px solid var(--mr-border);
  border-radius: var(--mr-radius);
  padding: 1rem 1.1rem;
  box-shadow: var(--mr-shadow);
}}
.mr-card.accent {{ border-color: var(--mr-accent-line); background:
  linear-gradient(180deg, rgba(121,89,237,0.08), rgba(121,89,237,0.02)), var(--mr-surface); }}
.mr-grid {{ display: grid; gap: 0.75rem; }}
.mr-grid.c2 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
.mr-grid.c3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
.mr-grid.c4 {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
.mr-kpi {{
  background: var(--mr-surface);
  border: 1px solid var(--mr-border);
  border-radius: var(--mr-radius);
  padding: 0.95rem 1.05rem 0.9rem 1.05rem;
  min-width: 0;
}}
.mr-kpi.accent {{ border-color: var(--mr-accent-line); }}
.mr-kpi-label {{
  color: var(--mr-muted); font-size: 0.74rem; font-weight: 500; letter-spacing: 0.01em;
  display: flex; align-items: center; gap: 0.4rem;
}}
.mr-kpi-value {{
  color: var(--mr-text-strong); font-size: 1.6rem; font-weight: 620; letter-spacing: -0.02em;
  line-height: 1.2; margin-top: 0.4rem; font-variant-numeric: tabular-nums;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}}
.mr-kpi-value.mono {{ font-family: var(--mr-mono); font-size: 1.02rem; font-weight: 500; letter-spacing: 0; padding-top: 0.35rem; }}
.mr-kpi-note {{ color: var(--mr-subtle); font-size: 0.76rem; margin-top: 0.35rem; line-height: 1.45; }}
.mr-dot {{ width: 7px; height: 7px; border-radius: 99px; display: inline-block; flex: none; }}

/* strategy comparison cards */
.mr-strat-head {{ display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; }}
.mr-strat-name {{ color: var(--mr-text-strong); font-weight: 600; font-size: 0.92rem; display: flex; align-items: center; gap: 0.5rem; }}
.mr-strat-big {{ color: var(--mr-text-strong); font-size: 1.85rem; font-weight: 620; letter-spacing: -0.02em;
  margin-top: 0.55rem; font-variant-numeric: tabular-nums; line-height: 1.1; }}
.mr-strat-big small {{ color: var(--mr-muted); font-size: 0.78rem; font-weight: 500; margin-left: 0.35rem; letter-spacing: 0; }}
.mr-bars {{ margin-top: 0.8rem; display: grid; gap: 0.45rem; }}
.mr-bar-row {{ display: grid; grid-template-columns: 76px 1fr 44px; align-items: center; gap: 0.6rem; font-size: 0.76rem; }}
.mr-bar-row .k {{ color: var(--mr-muted); }}
.mr-bar-row .v {{ color: var(--mr-text); text-align: right; font-variant-numeric: tabular-nums; }}
.mr-bar-track {{ height: 6px; border-radius: 99px; background: rgba(140,145,166,0.14); overflow: hidden; }}
.mr-bar-fill {{ height: 100%; border-radius: 99px; }}

/* ---------- pills and chips ---------- */
.mr-pill {{
  display: inline-flex; align-items: center; gap: 0.35rem;
  padding: 0.18rem 0.55rem; border-radius: 999px;
  font-size: 0.72rem; font-weight: 550; line-height: 1.35;
  border: 1px solid var(--mr-border-strong); color: var(--mr-text);
  background: rgba(140,145,166,0.08); white-space: nowrap;
}}
.mr-pill::before {{ content: ""; width: 6px; height: 6px; border-radius: 99px; background: currentColor; opacity: 0.9; }}
.mr-pill.plain::before {{ display: none; }}
.mr-pill.ok {{ background: rgba(67,185,142,0.10); border-color: rgba(67,185,142,0.28); color: #8EDDBE; }}
.mr-pill.warn {{ background: rgba(227,168,87,0.10); border-color: rgba(227,168,87,0.28); color: #F0C88E; }}
.mr-pill.bad {{ background: rgba(229,106,114,0.10); border-color: rgba(229,106,114,0.30); color: #F2A2A8; }}
.mr-pill.neutral {{ background: var(--mr-accent-soft); border-color: rgba(121,89,237,0.32); color: var(--mr-lavender); }}
.mr-chips {{ display: flex; flex-wrap: wrap; gap: 0.4rem; align-items: center; }}
.mr-chip {{
  display: inline-flex; align-items: center; gap: 0.35rem; max-width: 100%;
  font-family: var(--mr-mono); font-size: 0.74rem; color: var(--mr-lavender);
  background: rgba(121,89,237,0.09); border: 1px solid rgba(121,89,237,0.22);
  border-radius: 6px; padding: 0.16rem 0.5rem;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}}
.mr-chip.grey {{ color: var(--mr-muted); background: rgba(140,145,166,0.07); border-color: var(--mr-border-strong); }}
.mr-meta {{ display: flex; flex-wrap: wrap; gap: 0.3rem 1.1rem; color: var(--mr-muted); font-size: 0.8rem; }}
.mr-meta span b {{ color: var(--mr-text); font-weight: 550; }}

/* ---------- key/value ---------- */
.mr-kv {{ display: grid; grid-template-columns: minmax(110px, 150px) 1fr; gap: 0.45rem 1rem; font-size: 0.84rem; }}
.mr-kv .k {{ color: var(--mr-subtle); }}
.mr-kv .v {{ color: var(--mr-text); word-break: break-word; min-width: 0; }}

/* ---------- documents list (knowledge base) ---------- */
.mr-doc {{
  display: grid; grid-template-columns: 34px 1fr auto; gap: 0.85rem; align-items: start;
  background: var(--mr-surface); border: 1px solid var(--mr-border); border-radius: var(--mr-radius);
  padding: 0.85rem 1rem;
}}
.mr-doc + .mr-doc {{ margin-top: 0.55rem; }}
.mr-doc-icon {{
  width: 34px; height: 34px; border-radius: 8px; display: grid; place-items: center;
  background: var(--mr-accent-soft); color: var(--mr-accent2); font-size: 0.7rem; font-weight: 650;
  border: 1px solid rgba(121,89,237,0.22); letter-spacing: 0.03em;
}}
.mr-doc-title {{ color: var(--mr-text-strong); font-weight: 580; font-size: 0.92rem; line-height: 1.35; }}
.mr-doc-sub {{ color: var(--mr-muted); font-size: 0.78rem; margin-top: 0.3rem; display: flex; flex-wrap: wrap; gap: 0.25rem 0.9rem; }}
.mr-doc-note {{ color: var(--mr-subtle); font-size: 0.78rem; margin-top: 0.4rem; line-height: 1.5; }}
.mr-doc-side {{ display: flex; flex-direction: column; align-items: flex-end; gap: 0.35rem; }}
.mr-row-sep {{ border-top: 1px solid var(--mr-border); margin: 0.1rem 0 -0.2rem 0; }}
.mr-num {{ color: var(--mr-text); font-variant-numeric: tabular-nums; font-size: 0.86rem; }}
[class*="st-key-mr-"] .mr-section {{ margin-top: 0.1rem; }}
.mr-details {{ margin-top: 0.5rem; }}
.mr-details summary {{ color: var(--mr-muted); font-size: 0.78rem; cursor: pointer; }}
.mr-details summary:hover {{ color: var(--mr-text); }}

/* ---------- empty / callout ---------- */
.mr-empty {{
  border: 1px dashed var(--mr-border-strong); border-radius: var(--mr-radius);
  padding: 1.5rem 1.25rem; text-align: center; background: rgba(18,21,31,0.55);
}}
.mr-empty-title {{ color: var(--mr-text-strong); font-weight: 600; font-size: 0.95rem; }}
.mr-empty-body {{ color: var(--mr-muted); font-size: 0.84rem; margin-top: 0.35rem; line-height: 1.55; }}
.mr-label {{
  color: var(--mr-subtle); font-size: 0.7rem; font-weight: 600; letter-spacing: 0.08em;
  text-transform: uppercase; margin: 0.45rem 0 0.1rem 0;
}}

/* ---------- Streamlit widgets ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {{ border-radius: var(--mr-radius); }}
div[data-testid="stVerticalBlockBorderWrapper"] {{
  border-color: var(--mr-border) !important;
}}
.mr-answer-head {{
  display: flex; align-items: center; justify-content: space-between; gap: 0.6rem 1.2rem; flex-wrap: wrap;
  padding-bottom: 0.75rem; border-bottom: 1px solid var(--mr-border); margin-bottom: 0.2rem;
}}
[class*="st-key-mr-card"], [class*="st-key-mr-answer"], [class*="st-key-mr-panel"], [class*="st-key-mr-refused"] {{
  background: var(--mr-surface);
  border: 1px solid var(--mr-border);
  border-radius: var(--mr-radius);
  padding: 1rem 1.1rem 1.05rem 1.1rem;
  box-shadow: var(--mr-shadow);
}}
[class*="st-key-mr-answer"] {{
  border-color: var(--mr-accent-line);
  background: linear-gradient(180deg, rgba(121,89,237,0.07), rgba(121,89,237,0.015) 60%), var(--mr-surface);
}}
[class*="st-key-mr-answer"] [data-testid="stMarkdownContainer"] p, [class*="st-key-mr-answer"] li {{ font-size: 0.96rem; line-height: 1.7; }}
[class*="st-key-mr-answer"] [data-testid="stCaptionContainer"] p {{ font-size: 0.8rem; line-height: 1.5; }}
.mr-kv code, .mr-doc code, .mr-meta code {{ color: var(--mr-lavender) !important; background: rgba(121,89,237,0.10) !important; }}
[class*="st-key-mr-refused"] {{
  border-color: rgba(227,168,87,0.35) !important;
  background: linear-gradient(180deg, rgba(227,168,87,0.06), rgba(227,168,87,0.01) 60%), var(--mr-surface) !important;
}}

/* buttons */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
  border-radius: 8px; font-weight: 550; font-size: 0.85rem;
  padding: 0.42rem 0.95rem; min-height: 2.35rem;
  transition: background 120ms ease, border-color 120ms ease;
}}
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
  background: var(--mr-elevated); color: var(--mr-text);
  border: 1px solid var(--mr-border-strong);
}}
.stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {{
  background: var(--mr-hover); border-color: #3A4158; color: var(--mr-text-strong);
}}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"],
.stButton > button[data-testid="stBaseButton-primary"], .stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"] {{
  background: var(--mr-accent); color: #fff; border: 1px solid rgba(255,255,255,0.10);
  box-shadow: 0 6px 18px -10px rgba(121,89,237,0.9);
}}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover, .stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{
  background: var(--mr-accent-hover); color: #fff;
}}
.stButton > button:focus-visible, .stFormSubmitButton > button:focus-visible {{
  box-shadow: 0 0 0 3px rgba(121,89,237,0.32);
}}
.stButton > button:disabled, .stFormSubmitButton > button:disabled {{ opacity: 0.45; }}

/* inputs */
div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input, .stTextArea textarea,
div[data-baseweb="input"], div[data-baseweb="textarea"], div[data-baseweb="base-input"] {{
  background-color: var(--mr-bg2) !important;
  color: var(--mr-text) !important;
  border-color: var(--mr-border-strong) !important;
  border-radius: 8px !important;
}}
.stTextArea textarea {{ font-size: 0.95rem; line-height: 1.55; }}
div[data-baseweb="select"] > div:focus-within, div[data-baseweb="input"]:focus-within,
div[data-baseweb="textarea"]:focus-within {{
  border-color: var(--mr-accent) !important;
  box-shadow: 0 0 0 3px rgba(121,89,237,0.18) !important;
}}
.stTextInput label p, .stSelectbox label p, .stNumberInput label p, .stTextArea label p,
.stRadio > label p, .stFileUploader label p {{
  color: var(--mr-muted) !important; font-size: 0.78rem !important; font-weight: 500 !important;
}}
div[data-testid="stForm"] {{
  border: 1px solid var(--mr-border); border-radius: var(--mr-radius);
  background: var(--mr-surface); padding: 1rem 1.1rem;
}}

/* main-area radios as a segmented control */
[data-testid="stMain"] div[role="radiogroup"] {{ gap: 0.35rem; flex-wrap: wrap; }}
[data-testid="stMain"] label[data-testid="stRadioOption"] {{
  background: var(--mr-surface); border: 1px solid var(--mr-border-strong); border-radius: 8px;
  padding: 0.3rem 0.8rem; margin: 0; cursor: pointer;
}}
[data-testid="stMain"] label[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
[data-testid="stMain"] label[data-testid="stRadioOption"] p {{ font-size: 0.82rem; color: var(--mr-muted); margin: 0; }}
[data-testid="stMain"] label[data-testid="stRadioOption"]:hover {{ border-color: #3A4158; }}
[data-testid="stMain"] label[data-testid="stRadioOption"][data-selected="true"] {{
  background: var(--mr-accent-soft); border-color: rgba(121,89,237,0.45);
}}
[data-testid="stMain"] label[data-testid="stRadioOption"][data-selected="true"] p {{ color: var(--mr-text-strong); }}
/* tabs */
div[data-baseweb="tab-list"] {{ gap: 0.25rem; border-bottom: 1px solid var(--mr-border); }}
button[data-baseweb="tab"] {{
  background: transparent; padding: 0.55rem 0.8rem; border-radius: 7px 7px 0 0; height: auto;
}}
button[data-baseweb="tab"] p {{ font-size: 0.85rem; font-weight: 550; color: var(--mr-muted); }}
button[data-baseweb="tab"][aria-selected="true"] p {{ color: var(--mr-text-strong); }}
button[data-baseweb="tab"]:hover p {{ color: var(--mr-text); }}
div[data-baseweb="tab-highlight"] {{ background-color: var(--mr-accent) !important; height: 2px; }}
div[data-baseweb="tab-border"] {{ display: none; }}
div[data-baseweb="tab-panel"] {{ padding-top: 0.9rem; }}

/* expanders */
div[data-testid="stExpander"] details {{
  background: var(--mr-surface); border: 1px solid var(--mr-border) !important; border-radius: var(--mr-radius);
}}
div[data-testid="stExpander"] details summary {{ padding: 0.65rem 0.9rem; }}
div[data-testid="stExpander"] details summary:hover {{ background: var(--mr-hover); border-radius: var(--mr-radius); }}
div[data-testid="stExpander"] details summary p {{ font-size: 0.86rem; color: var(--mr-text); font-weight: 500; }}
div[data-testid="stExpander"] details[open] summary {{ border-bottom: 1px solid var(--mr-border); border-radius: var(--mr-radius) var(--mr-radius) 0 0; }}
div[data-testid="stExpanderDetails"] {{ padding: 0.85rem 1rem 1rem 1rem; }}

/* metrics (kept for any remaining st.metric) */
div[data-testid="stMetric"] {{
  background: var(--mr-surface); border: 1px solid var(--mr-border); border-radius: var(--mr-radius);
  padding: 0.8rem 0.95rem;
}}
div[data-testid="stMetric"] label p {{ color: var(--mr-muted) !important; font-size: 0.74rem !important; }}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {{ color: var(--mr-text-strong); font-size: 1.3rem; font-weight: 600; }}

/* dataframes */
div[data-testid="stDataFrame"], div[data-testid="stTable"] {{
  border: 1px solid var(--mr-border); border-radius: var(--mr-radius); overflow: hidden;
}}

/* code blocks */
div[data-testid="stCode"] pre, .stCode pre, pre {{
  background: var(--mr-bg2) !important;
  border: 1px solid var(--mr-border); border-radius: 8px;
}}
div[data-testid="stCode"] code, .stCode code, pre code {{
  font-family: var(--mr-mono); font-size: 0.8rem; color: #CBD0DE; background: transparent; border: 0; padding: 0;
}}
div[data-testid="stCode"] .token.title, div[data-testid="stCode"] .token.important {{ color: var(--mr-accent2) !important; font-weight: 600; }}
div[data-testid="stCode"] .token.bold {{ color: var(--mr-lavender) !important; }}
div[data-testid="stCode"] .token.punctuation {{ color: var(--mr-subtle) !important; }}
div[data-testid="stCode"] .token.string, div[data-testid="stCode"] .token.url {{ color: #8EDDBE !important; }}
div[data-testid="stCode"] .token.number {{ color: #F0C88E !important; }}
div[data-testid="stCode"] .token.keyword, div[data-testid="stCode"] .token.property {{ color: var(--mr-accent2) !important; }}
div[data-testid="stJson"] {{ background: var(--mr-bg2); border: 1px solid var(--mr-border); border-radius: 8px; padding: 0.4rem; }}

/* alerts: tinted, restrained */
div[data-testid="stAlert"] {{ border-radius: var(--mr-radius); }}
div[data-testid="stAlert"] > div {{ border-radius: var(--mr-radius); border: 1px solid transparent; padding: 0.7rem 0.9rem; }}
div[data-testid^="stAlertContent"] {{ background: transparent !important; }}
div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{ background: rgba(111,168,220,0.08) !important; border: 1px solid rgba(111,168,220,0.22) !important; }}
div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{ background: rgba(67,185,142,0.08) !important; border: 1px solid rgba(67,185,142,0.24) !important; }}
div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{ background: rgba(227,168,87,0.08) !important; border: 1px solid rgba(227,168,87,0.26) !important; }}
div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{ background: rgba(229,106,114,0.08) !important; border: 1px solid rgba(229,106,114,0.28) !important; }}
div[data-testid="stAlertContentInfo"] {{ color: #C7DBEE !important; }}
div[data-testid="stAlertContentSuccess"] {{ color: #B7E9D4 !important; }}
div[data-testid="stAlertContentWarning"] {{ color: #F3D7AE !important; }}
div[data-testid="stAlertContentError"] {{ color: #F6C2C6 !important; }}
div[data-testid="stAlert"] p {{ font-size: 0.86rem; line-height: 1.55; color: inherit; }}

/* file uploader */
section[data-testid="stFileUploaderDropzone"] {{
  background: linear-gradient(180deg, rgba(121,89,237,0.06), rgba(121,89,237,0.015)), var(--mr-bg2);
  border: 1px dashed rgba(121,89,237,0.45); border-radius: var(--mr-radius); padding: 1.1rem 1rem;
}}
section[data-testid="stFileUploaderDropzone"]:hover {{ border-color: var(--mr-accent); }}
section[data-testid="stFileUploaderDropzone"] button {{
  background: var(--mr-accent) !important; color: #fff !important; border: 0 !important; border-radius: 8px !important;
}}
[data-testid="stFileUploaderDropzoneInstructions"] span, [data-testid="stFileUploaderDropzoneInstructions"] small {{ color: var(--mr-muted) !important; }}

/* chat */
div[data-testid="stChatMessage"] {{
  background: transparent; padding: 0.35rem 0; gap: 0.75rem;
}}
div[data-testid="stChatMessageAvatarUser"], div[data-testid="stChatMessageAvatarAssistant"] {{
  border-radius: 8px; background: var(--mr-elevated); border: 1px solid var(--mr-border-strong);
}}
div[data-testid="stChatMessageAvatarAssistant"] {{ background: var(--mr-accent-soft); border-color: rgba(121,89,237,0.35); color: var(--mr-lavender); }}
div[data-testid="stChatInput"] {{ border-radius: 12px; }}
div[data-testid="stChatInput"] > div {{ background: var(--mr-surface) !important; border: 1px solid var(--mr-border-strong) !important; border-radius: 12px !important; }}
div[data-testid="stChatInput"] textarea {{ color: var(--mr-text) !important; }}
div[data-testid="stText"], .stText {{ color: var(--mr-text); font-size: 0.88rem; line-height: 1.6; }}
div[data-testid="stText"] div {{ white-space: pre-wrap; word-break: break-word; }}

/* status widget */
div[data-testid="stStatusWidget"], div[data-testid="stExpander"]:has(div[data-testid="stStatusWidget"]) {{ border-radius: var(--mr-radius); }}

/* ---------- responsive ---------- */
/* ---------- home ---------- */
.mr-home-hero {{ padding: 1.6rem 0 1.3rem 0; max-width: 880px; }}
.mr-home-eyebrow {{ color: var(--mr-lavender); font-size: 0.78rem; font-weight: 600; letter-spacing: 0.04em;
  text-transform: uppercase; }}
.mr-home-tagline {{ color: var(--mr-text-strong); font-size: 2.35rem !important; line-height: 1.15 !important;
  font-weight: 680 !important; letter-spacing: -0.025em; margin: 0.55rem 0 0.7rem 0 !important; padding: 0 !important; }}
.mr-home-lede {{ color: var(--mr-muted); font-size: 1.02rem; line-height: 1.6; max-width: 700px; margin: 0; }}
[class*="st-key-mr-home-"] {{
  background: var(--mr-surface); border: 1px solid var(--mr-border); border-radius: var(--mr-radius);
  padding: 1.15rem 1.2rem 1.1rem 1.2rem; height: 100%;
}}
[class*="st-key-mr-home-workspace"] {{ border-color: var(--mr-accent-line); background:
  linear-gradient(180deg, rgba(121,89,237,0.09), rgba(121,89,237,0.015) 70%), var(--mr-surface); }}
.mr-home-title {{ color: var(--mr-text-strong); font-size: 1.25rem; font-weight: 640; margin: 0.25rem 0 0.4rem 0; }}
.mr-home-body {{ color: var(--mr-muted); font-size: 0.9rem; line-height: 1.6; }}
.mr-home-points {{ margin: 0.7rem 0 0.9rem 1.05rem; padding: 0; color: var(--mr-text); font-size: 0.86rem;
  line-height: 1.75; }}
/* ---------- public shell: top navigation ---------- */
.st-key-mr-topbar {{
  margin: -1.6rem 0 0.6rem 0; padding: 0.55rem 0;
  border-bottom: 1px solid var(--mr-border);
}}
.st-key-mr-topbar .mr-topbrand {{ padding: 0; }}
.st-key-mr-topbar [data-testid="stRadio"] > div {{ justify-content: flex-end; }}
.st-key-mr-topbar [role="radiogroup"] {{ gap: 0.25rem; flex-wrap: wrap; justify-content: flex-end; }}
.st-key-mr-topbar [role="radiogroup"] label {{
  margin: 0 !important; padding: 0.38rem 0.8rem; border-radius: 999px; cursor: pointer;
  border: 1px solid transparent; transition: background .15s, border-color .15s;
}}
.st-key-mr-topbar [role="radiogroup"] label > div:first-child {{ display: none; }}
.st-key-mr-topbar [role="radiogroup"] label p {{ font-size: 0.9rem; font-weight: 550; color: var(--mr-muted); }}
.st-key-mr-topbar [role="radiogroup"] label:hover {{ background: var(--mr-hover); }}
.st-key-mr-topbar [role="radiogroup"] label:has(input:checked) {{
  background: var(--mr-accent-soft); border-color: var(--mr-accent-line);
}}
.st-key-mr-topbar [role="radiogroup"] label:has(input:checked) p {{ color: var(--mr-text-strong); }}
.mr-pagehead {{ margin: 0.9rem 0 1.1rem 0; }}
.mr-pagetitle {{ font-size: 2rem !important; font-weight: 680 !important; letter-spacing: -0.025em;
  color: var(--mr-text-strong); margin: 0 !important; padding: 0 !important; line-height: 1.15 !important; }}
.mr-pagesub {{ color: var(--mr-muted); font-size: 1rem; margin: 0.4rem 0 0 0; max-width: 760px; }}
.mr-footer {{ margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--mr-border);
  color: var(--mr-subtle); font-size: 0.78rem; }}

/* ---------- landing ---------- */
.st-key-mr-hero {{ padding: 3.2rem 0 1.4rem 0; max-width: 980px; }}
.mr-home-eyebrow {{ display: inline-flex; align-items: center; gap: 0.5rem; padding: 0.3rem 0.75rem;
  border: 1px solid var(--mr-accent-line); border-radius: 999px; background: var(--mr-accent-soft);
  text-transform: none !important; letter-spacing: 0 !important; font-size: 0.82rem !important; }}
.mr-home-eyebrow span {{ width: 7px; height: 7px; border-radius: 50%; background: var(--mr-accent); }}
.st-key-mr-hero .mr-home-tagline {{ font-size: 3.6rem !important; line-height: 1.04 !important;
  letter-spacing: -0.04em; font-weight: 720 !important; margin: 1.1rem 0 1rem 0 !important;
  background: linear-gradient(180deg, #FFFFFF 30%, #B9A9F7 130%); -webkit-background-clip: text;
  background-clip: text; color: transparent !important; }}
.st-key-mr-hero .mr-home-lede {{ font-size: 1.15rem; max-width: 720px; margin-bottom: 1.2rem; }}
.st-key-mr-hero button {{ min-height: 2.9rem; font-size: 0.95rem; }}
.mr-facts {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin: 1.2rem 0 0.4rem 0;
  border-top: 1px solid var(--mr-border); border-bottom: 1px solid var(--mr-border); }}
.mr-facts div {{ padding: 1.1rem 1rem 1.1rem 0; }}
.mr-facts div + div {{ padding-left: 1.1rem; border-left: 1px solid var(--mr-border); }}
.mr-facts b {{ display: block; color: var(--mr-text-strong); font-size: 1.9rem; font-weight: 680;
  letter-spacing: -0.03em; }}
.mr-facts span {{ display: block; color: var(--mr-muted); font-size: 0.85rem; line-height: 1.45; margin-top: 0.2rem; }}
.mr-home-h2 {{ color: var(--mr-text-strong); font-size: 1.45rem; font-weight: 660; letter-spacing: -0.02em;
  margin: 2.2rem 0 0.2rem 0; }}
.mr-home-kicker {{ color: var(--mr-lavender); font-size: 0.8rem; font-weight: 600; }}
.mr-home-steps {{ margin: 0.8rem 0 1rem 1.1rem; padding: 0; color: var(--mr-text); font-size: 0.92rem;
  line-height: 1.85; }}

/* ---------- AI workspace ---------- */
.mr-ws-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 0.6rem;
  color: var(--mr-text-strong); font-size: 1.05rem; font-weight: 640; }}
.mr-ws-count {{ color: var(--mr-subtle); font-size: 0.8rem; font-weight: 500; }}
.st-key-mr-ws-docs {{ background: var(--mr-surface); border: 1px solid var(--mr-border);
  border-radius: 14px; padding: 1.1rem 1.1rem 0.9rem 1.1rem; }}
.st-key-mr-ws-docs [data-testid="stFileUploaderDropzone"] {{ border: 1.5px dashed var(--mr-accent-line);
  background: var(--mr-accent-soft); border-radius: 12px; padding: 1.3rem 1rem; }}
[class*="st-key-mr-doc-"] {{ border-top: 1px solid var(--mr-border); padding-top: 0.8rem; gap: 0.35rem !important; }}
[class*="st-key-mr-doc-"] [data-testid="stText"] {{ font-family: var(--mr-font); font-weight: 600;
  color: var(--mr-text-strong); font-size: 0.95rem; word-break: break-word; }}
[class*="st-key-mr-answer-"] [data-testid="stText"],
[class*="st-key-mr-src-"] [data-testid="stText"],
[class*="st-key-mr-preview-"] [data-testid="stText"] {{
  font-family: var(--mr-font); white-space: pre-wrap; word-break: break-word; line-height: 1.65; }}
[class*="st-key-mr-answer-"] [data-testid="stText"] {{ color: var(--mr-text-strong); font-size: 1rem; }}
[class*="st-key-mr-src-"], [class*="st-key-mr-preview-"] {{ border-left: 3px solid var(--mr-accent);
  background: rgba(121,89,237,0.06); border-radius: 0 8px 8px 0; padding: 0.6rem 0.8rem;
  max-height: 340px; overflow-y: auto; }}
[class*="st-key-mr-src-"] [data-testid="stText"],
[class*="st-key-mr-preview-"] [data-testid="stText"] {{ font-size: 0.88rem; color: var(--mr-text); }}
.st-key-mr-ws-chat [data-testid="stChatMessage"] {{ background: transparent; padding: 0.6rem 0; }}
.st-key-mr-ws-chat [data-testid="stPopover"] button {{ justify-content: flex-start; font-size: 0.82rem;
  border-color: var(--mr-accent-line); height: auto; min-height: 2.4rem; }}
.st-key-mr-ws-chat [data-testid="stPopover"] button p,
.st-key-mr-ws-chat [data-testid="stPopover"] button div {{ white-space: normal !important;
  overflow: visible !important; text-overflow: clip !important; text-align: left; word-break: break-word; }}
.st-key-mr-ws-chat [class*="st-key-visitor_pdf_suggest_"] button {{ border-radius: 999px; font-size: 0.86rem; }}
.mr-ws-intro {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.8rem; margin: 0.6rem 0; }}
.mr-ws-intro div {{ display: flex; gap: 0.7rem; padding: 1rem; border: 1px solid var(--mr-border);
  border-radius: 12px; background: var(--mr-surface); }}
.mr-ws-intro b {{ flex: none; width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center;
  background: var(--mr-accent-soft); color: var(--mr-lavender); font-size: 0.8rem; }}
.mr-ws-intro span {{ color: var(--mr-muted); font-size: 0.85rem; line-height: 1.5; }}
.mr-ws-intro strong {{ display: block; color: var(--mr-text-strong); font-weight: 620; margin-bottom: 0.15rem; }}

.mr-home-how {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.75rem; margin-top: 1.1rem; }}
.mr-home-how div {{ border-top: 1px solid var(--mr-border); padding-top: 0.7rem; }}
.mr-home-how b {{ display: block; color: var(--mr-text-strong); font-size: 0.86rem; font-weight: 600; }}
.mr-home-how span {{ display: block; color: var(--mr-subtle); font-size: 0.8rem; line-height: 1.5; margin-top: 0.25rem; }}

@media (max-width: 1100px) {{
  .mr-home-how {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .mr-grid.c4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .block-container, [data-testid="stMainBlockContainer"] {{ padding-left: 1.4rem; padding-right: 1.4rem; }}
}}
@media (max-width: 760px) {{
  .mr-home-tagline, .st-key-mr-hero .mr-home-tagline {{ font-size: 2.2rem !important; }}
  .st-key-mr-hero {{ padding-top: 1.6rem; }}
  .mr-home-how, .mr-ws-intro {{ grid-template-columns: 1fr; }}
  .mr-facts {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .mr-facts div + div {{ border-left: none; padding-left: 0; }}
  .mr-pagetitle {{ font-size: 1.6rem !important; }}
  .st-key-mr-topbar [role="radiogroup"] {{ justify-content: flex-start; }}
  .st-key-mr-topbar [role="radiogroup"] label {{ padding: 0.3rem 0.6rem; }}
  .mr-grid.c2, .mr-grid.c3, .mr-grid.c4 {{ grid-template-columns: 1fr; }}
  .mr-header {{ flex-direction: column; align-items: flex-start; }}
  .mr-header-aside {{ justify-content: flex-start; }}
  .mr-kv {{ grid-template-columns: 1fr; }}
  .mr-doc {{ grid-template-columns: 34px 1fr; }}
  .mr-doc-side {{ grid-column: 2; align-items: flex-start; flex-direction: row; }}
}}
</style>
"""


def inject_theme() -> None:
    """Inject the global stylesheet (call once per run, before any content)."""
    st.markdown(_css(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------- layout


def html_block(markup: str) -> None:
    """Render trusted component markup (callers escape every dynamic value)."""
    st.markdown(markup, unsafe_allow_html=True)


def page_header(title: str, description: str = "", *, crumb: str = APP_NAME, aside_html: str = "") -> None:
    html_block(
        '<div class="mr-header"><div>'
        f'<div class="mr-crumb">{esc(crumb)} &nbsp;/&nbsp; <b>{esc(title)}</b></div>'
        f'<div class="mr-title">{esc(title)}</div>'
        + (f'<div class="mr-desc">{esc(description)}</div>' if description else "")
        + "</div>"
        + (f'<div class="mr-header-aside">{aside_html}</div>' if aside_html else "")
        + "</div>"
    )


def render_app_header(page_title: str | None = None, description: str = "", aside_html: str = "") -> None:
    """Backward-compatible page header."""
    page_header(page_title or APP_NAME, description, aside_html=aside_html)


def section_title(text: str, hint: str = "") -> None:
    html_block(
        f'<div class="mr-section"><div class="mr-section-title">{esc(text)}</div>'
        + (f'<div class="mr-section-hint">{esc(hint)}</div>' if hint else "")
        + "</div>"
    )


def label(text: str) -> None:
    html_block(f'<div class="mr-label">{esc(text)}</div>')


def status_pill(text: str, tone: str = "neutral", *, dot: bool = True) -> str:
    tone = tone if tone in {"ok", "warn", "bad", "neutral"} else "neutral"
    plain = "" if dot else " plain"
    return f'<span class="mr-pill {tone}{plain}">{esc(text)}</span>'


def chip(text: Any, *, grey: bool = False, title: str | None = None) -> str:
    t = f' title="{esc(title)}"' if title else ""
    return f'<span class="mr-chip{" grey" if grey else ""}"{t}>{esc(text)}</span>'


def chips(items: Iterable[str]) -> str:
    return '<div class="mr-chips">' + "".join(items) + "</div>"


def meta_line(pairs: Sequence[tuple[str, Any]]) -> str:
    return '<div class="mr-meta">' + "".join(
        f"<span>{esc(k)} <b>{esc(v)}</b></span>" for k, v in pairs
    ) + "</div>"


def kpi_card(label_text: str, value: Any, note: str = "", *, mono: bool = False, accent: bool = False,
             color: str | None = None) -> str:
    dot = f'<span class="mr-dot" style="background:{esc(color)}"></span>' if color else ""
    return (
        f'<div class="mr-kpi{" accent" if accent else ""}">'
        f'<div class="mr-kpi-label">{dot}{esc(label_text)}</div>'
        f'<div class="mr-kpi-value{" mono" if mono else ""}" title="{esc(value)}">{esc(value)}</div>'
        + (f'<div class="mr-kpi-note">{esc(note)}</div>' if note else "")
        + "</div>"
    )


def kpi_row(cards: Sequence[str]) -> None:
    n = max(1, min(4, len(cards)))
    html_block(f'<div class="mr-grid c{n}">' + "".join(cards) + "</div>")


def kv_grid(pairs: Sequence[tuple[str, Any]], *, code_keys: Iterable[str] = ()) -> str:
    code = set(code_keys)
    out = []
    for k, v in pairs:
        val = "—" if v in (None, "") else v
        shown = f"<code>{esc(val)}</code>" if k in code and val != "—" else esc(val)
        out.append(f'<div class="k">{esc(k)}</div><div class="v">{shown}</div>')
    return '<div class="mr-kv">' + "".join(out) + "</div>"


def card(inner_html: str, *, accent: bool = False) -> str:
    return f'<div class="mr-card{" accent" if accent else ""}">{inner_html}</div>'


def empty_state(title: str, body: str = "") -> None:
    html_block(
        f'<div class="mr-empty"><div class="mr-empty-title">{esc(title)}</div>'
        + (f'<div class="mr-empty-body">{esc(body)}</div>' if body else "")
        + "</div>"
    )


def metric_bars(rows: Sequence[tuple[str, float | None]], color: str) -> str:
    """Compact labelled 0-1 bars for a strategy card."""
    out = []
    for name, val in rows:
        width = 0.0 if val is None else max(0.0, min(1.0, float(val))) * 100
        out.append(
            f'<div class="mr-bar-row"><div class="k">{esc(name)}</div>'
            f'<div class="mr-bar-track"><div class="mr-bar-fill" style="width:{width:.1f}%;background:{esc(color)}"></div></div>'
            f'<div class="v">{esc(fmt_metric(val))}</div></div>'
        )
    return '<div class="mr-bars">' + "".join(out) + "</div>"


# ---------------------------------------------------------------------------- formatting


def fmt_metric(value: Any, decimals: int = 3) -> str:
    if value is None or value == "" or value == "None":
        return "—"
    try:
        return f"{float(value):.{decimals}f}"
    except Exception:
        return str(value)


def fmt_ms(value: Any) -> str:
    """Latency with precision that suits its size (0.042 ms, 3.21 ms, 128 ms)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if v < 1:
        return f"{v:.3f} ms"
    if v < 100:
        return f"{v:.2f} ms"
    return f"{v:,.0f} ms"


def to_float(value: Any) -> float | None:
    try:
        if value in (None, "", "None"):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------- charts


def configure_altair_chart(chart: alt.Chart) -> alt.Chart:
    """Apply the shared chart theme: transparent, quiet grid, Inter labels, top legend."""
    p = PALETTE
    return (
        chart.properties(background="transparent", padding={"left": 4, "right": 8, "top": 8, "bottom": 4})
        .configure(font="Inter")
        .configure_view(strokeOpacity=0, fill="transparent")
        .configure_axis(
            gridColor="rgba(140,145,166,0.10)",
            gridDash=[2, 3],
            domain=False,
            tickColor="rgba(140,145,166,0.18)",
            tickSize=4,
            labelColor=p["muted"],
            titleColor=p["muted"],
            labelFontSize=11,
            titleFontSize=11,
            titleFontWeight=500,
            labelPadding=6,
            titlePadding=10,
        )
        .configure_axisX(grid=False, domain=True, domainColor="rgba(140,145,166,0.22)")
        .configure_title(color=p["text"], fontSize=12, fontWeight=600, anchor="start", offset=10)
        .configure_legend(
            labelColor=p["text"],
            titleColor=p["muted"],
            labelFontSize=11,
            titleFontSize=11,
            orient="top",
            direction="horizontal",
            symbolType="circle",
            symbolSize=70,
            columnPadding=14,
            padding=0,
            offset=12,
        )
        .configure_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
    )


def _color_scale(colors: Sequence[str], order: Sequence[str] | None) -> alt.Scale:
    """Fixed series-to-colour mapping (Altair otherwise assigns colours alphabetically)."""
    if order:
        return alt.Scale(domain=list(order), range=list(colors)[: len(order)])
    return alt.Scale(range=list(colors))


def grouped_metric_chart(
    data: list[dict[str, Any]],
    *,
    value_title: str,
    color_field: str = "strategy",
    x_field: str = "k",
    colors: Sequence[str] = STRATEGY_COLORS,
    height: int = 300,
    domain_max: float | None = 1.0,
    value_format: str = ".3f",
    series_order: Sequence[str] | None = None,
) -> alt.Chart:
    """Grouped vertical bars with value labels; shared by Dashboard and Benchmark Lab."""
    scale = alt.Scale(domain=[0, domain_max]) if domain_max is not None else alt.Undefined
    base = alt.Chart(alt.Data(values=data)).encode(
        x=alt.X(f"{x_field}:N", title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12, labelColor=PALETTE["text"])),
        xOffset=alt.XOffset(f"{color_field}:N", sort=list(series_order) if series_order else "ascending"),
        y=alt.Y("value:Q", title=value_title, scale=scale, axis=alt.Axis(format=value_format, tickCount=5)),
        color=alt.Color(f"{color_field}:N", title=None, sort=list(series_order) if series_order else "ascending",
                        scale=_color_scale(colors, series_order)),
        tooltip=[
            alt.Tooltip(f"{color_field}:N", title="Series"),
            alt.Tooltip(f"{x_field}:N", title="Group"),
            alt.Tooltip("value:Q", title=value_title, format=value_format),
        ],
    )
    bars = base.mark_bar(width={"band": 0.82})
    text = base.mark_text(dy=-7, fontSize=10, color=PALETTE["muted"]).encode(
        text=alt.Text("value:Q", format=value_format)
    )
    return configure_altair_chart((bars + text).properties(height=height))


def horizontal_bar_chart(
    data: list[dict[str, Any]],
    *,
    value_title: str,
    category_field: str = "strategy",
    color_field: str | None = None,
    colors: Sequence[str] = STRATEGY_COLORS,
    height: int | None = None,
    value_format: str = ".3f",
    series_order: Sequence[str] | None = None,
    category_order: Sequence[str] | None = None,
) -> alt.Chart:
    """Horizontal bars (optionally grouped) with value labels, for latency."""
    color_field = color_field or category_field
    grouped = color_field != category_field
    n_rows = len({d[category_field] for d in data}) * (len({d[color_field] for d in data}) if grouped else 1)
    base = alt.Chart(alt.Data(values=data)).encode(
        y=alt.Y(f"{category_field}:N", title=None, sort=list(category_order) if category_order else None,
                axis=alt.Axis(labelFontSize=12, labelColor=PALETTE["text"], labelLimit=160)),
        x=alt.X("value:Q", title=value_title, axis=alt.Axis(format=value_format, tickCount=5)),
        color=alt.Color(f"{color_field}:N", title=None, scale=_color_scale(colors, series_order),
                        sort=list(series_order) if series_order else "ascending",
                        legend=alt.Legend() if grouped else None),
        tooltip=[
            alt.Tooltip(f"{category_field}:N", title="Strategy"),
            *([alt.Tooltip(f"{color_field}:N", title="Statistic")] if grouped else []),
            alt.Tooltip("value:Q", title=value_title, format=value_format),
        ],
    )
    if grouped:
        base = base.encode(yOffset=alt.YOffset(f"{color_field}:N", sort=list(series_order) if series_order else "ascending"))
    bars = base.mark_bar(height={"band": 0.78}, cornerRadiusTopRight=4, cornerRadiusBottomRight=4,
                         cornerRadiusTopLeft=0)
    text = base.mark_text(align="left", dx=5, fontSize=10, color=PALETTE["muted"]).encode(
        text=alt.Text("value:Q", format=value_format)
    )
    h = height or max(120, 30 * n_rows + 50)
    return configure_altair_chart((bars + text).properties(height=h))
