"""Design system for the Measured RAG Streamlit app.

"Modern AI Lab": dark colour tokens, typography, the stylesheet loader, small HTML
components (page header, KPI cards, chips, key-value grids, empty states) and
the shared Altair chart theme. Pages compose these instead of styling inline.

Every dynamic value placed into HTML here is escaped with ``html.escape``.
Visitor-derived text (public PDF page) is never passed to these helpers; that
page renders it with ``st.text``/``st.code`` only.
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import altair as alt
import streamlit as st

APP_TITLE = "MEASURED RAG"
APP_NAME = "Measured RAG"
APP_SUBTITLE = "Retrieval Intelligence & Benchmarking Platform"

# Near-black graphite layers, off-white type and one violet. Violet marks evidence, selection
# and focus; green, amber and red are reserved for statuses and are never chart series.
PALETTE = {
    "bg": "#0A0A0A",
    "surface": "#0F0F0F",
    "raised": "#161616",
    "hover": "#1C1C1C",
    "border": "#222222",
    "border_strong": "#353535",
    "text": "#CFCFCF",
    "text_strong": "#F2F2F2",
    "muted": "#949494",
    "faint": "#5C5C5C",
    "accent": "#8B7CF6",
    "accent_hover": "#A99EFA",
    "accent_soft": "#17142B",
    "mark": "#2B2456",
    "success": "#4CC38A",
    "warn": "#E2A336",
    "danger": "#EB6B60",
}

# Dense, BM25, Hybrid RRF: off-white, grey, violet. They differ in lightness as well as hue, so
# they stay apart under any colour-vision deficiency; each keeps its colour on every chart.
STRATEGY_COLORS = ["#EDEDED", "#7D7D7D", "#8B7CF6"]
LATENCY_COLORS = ["#B4C0D4", "#8592AA", "#5C6A85"]  # slate: never a strategy colour

REPO_URL = "https://github.com/jnkhushi/measured-rag"
# System fonts only: the page requests nothing from a font service.
CHART_FONT = "Segoe UI, -apple-system, BlinkMacSystemFont, Roboto, Helvetica Neue, Arial, sans-serif"
FONT_STACK = ('"Segoe UI Variable Text", "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, '
              '"Helvetica Neue", Arial, sans-serif')
DISPLAY_STACK = ('"Segoe UI Variable Display", "SF Pro Display", -apple-system, BlinkMacSystemFont, '
                 '"Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif')
MONO_STACK = ('ui-monospace, "Cascadia Mono", Consolas, "SFMono-Regular", Menlo, "Liberation Mono", '
              'monospace')
STYLESHEET = Path(__file__).with_name("modern_lab.css")


def esc(value: Any) -> str:
    """HTML-escape any value for use inside component markup."""
    return html.escape("" if value is None else str(value), quote=True)


def _css() -> str:
    """Colour tokens from PALETTE, then the stylesheet."""
    tokens = "".join(f"--mr-{k.replace('_', '-')}:{v};" for k, v in PALETTE.items())
    return (f"<style>:root{{{tokens}--mr-radius:8px;--mr-display:{DISPLAY_STACK};--mr-font:{FONT_STACK};--mr-mono:{MONO_STACK};}}\n"
            f"{STYLESHEET.read_text(encoding='utf-8')}</style>")


def inject_theme() -> None:
    """Inject the global stylesheet (call once per run, before any content)."""
    st.html(_css())


# ---------------------------------------------------------------------------- layout


def html_block(markup: str) -> None:
    """Render trusted component markup (callers escape every dynamic value)."""
    st.markdown(markup, unsafe_allow_html=True)


def start_at_top(page: str) -> None:
    """Open each page at its top: Streamlit otherwise keeps the previous page's scroll position.

    The script is a constant; ``page`` (one of the app's own page names) only makes the element
    change, and so run again, when the page does. Call it before the page content: after it, the
    element would be recreated, and scroll the reader away, whenever a filter adds or removes a block.
    """
    with st.container(key="mr-start"):
        st.html(f"<script>/* {esc(page)} */ document.querySelector('[data-testid=\"stMain\"]')?.scrollTo(0, 0);"
                "</script>", unsafe_allow_javascript=True)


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


def note(text: str, title: str = "", *, caution: bool = False) -> None:
    """A ruled note that qualifies a result (sample size, comparability, scope)."""
    html_block(f'<div class="mr-note{" caution" if caution else ""}">'
               + (f"<b>{esc(title)}.</b> " if title else "") + f"{esc(text)}</div>")


def units(states: Sequence[str], label_text: str) -> str:
    """Unit chart: one square per recorded item. States: on, off, quiet, warn, miss."""
    return (f'<div class="mr-units" role="img" aria-label="{esc(label_text)}" title="{esc(label_text)}">'
            + "".join(f'<i class="{esc(s)}"></i>' for s in states) + "</div>")


def status_pill(text: str, tone: str = "neutral", *, dot: bool = True) -> str:
    tone = tone if tone in {"ok", "warn", "bad", "neutral", "muted"} else "neutral"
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
    """Apply the shared chart theme: transparent, quiet grid, brand type, top legend."""
    p = PALETTE
    return (
        chart.properties(background="transparent", padding={"left": 4, "right": 8, "top": 8, "bottom": 4})
        .configure(font=CHART_FONT)
        .configure_view(strokeOpacity=0, fill="transparent")
        .configure_axis(
            gridColor=p["border"],
            domain=False,
            tickColor=p["border_strong"],
            tickSize=4,
            labelColor=p["muted"],
            titleColor=p["muted"],
            labelFontSize=12,
            titleFontSize=12,
            titleFontWeight=500,
            labelPadding=6,
            titlePadding=10,
        )
        .configure_axisX(grid=False, domain=True, domainColor=p["border_strong"])
        .configure_title(color=p["text"], fontSize=12, fontWeight=600, anchor="start", offset=10)
        .configure_legend(
            labelColor=p["text"],
            titleColor=p["muted"],
            labelFontSize=12,
            titleFontSize=12,
            orient="top",
            direction="horizontal",
            symbolType="square",
            symbolSize=70,
            columnPadding=14,
            padding=0,
            offset=24,
        )
        .configure_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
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
    text = base.mark_text(dy=-7, fontSize=11).encode(
        text=alt.Text("value:Q", format=value_format), color=alt.value(PALETTE["muted"])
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
    domain_max: float | None = None,
    category_title: str = "Strategy",
    series_title: str = "Statistic",
) -> alt.Chart:
    """Horizontal bars (optionally grouped) with value labels."""
    color_field = color_field or category_field
    grouped = color_field != category_field
    n_rows = len({d[category_field] for d in data}) * (len({d[color_field] for d in data}) if grouped else 1)
    base = alt.Chart(alt.Data(values=data)).encode(
        y=alt.Y(f"{category_field}:N", title=None, sort=list(category_order) if category_order else None,
                axis=alt.Axis(labelFontSize=12, labelColor=PALETTE["text"], labelLimit=160)),
        # A little room past domain_max keeps the value labels inside the plot.
        x=alt.X("value:Q", title=value_title, axis=alt.Axis(format=value_format, tickCount=5),
                scale=alt.Scale(domain=[0, domain_max * 1.12], nice=False) if domain_max else alt.Undefined),
        color=alt.Color(f"{color_field}:N", title=None, scale=_color_scale(colors, series_order),
                        sort=list(series_order) if series_order else "ascending",
                        legend=alt.Legend() if grouped else None),
        tooltip=[
            alt.Tooltip(f"{category_field}:N", title=category_title),
            *([alt.Tooltip(f"{color_field}:N", title=series_title)] if grouped else []),
            alt.Tooltip("value:Q", title=value_title, format=value_format),
        ],
    )
    if grouped:
        base = base.encode(yOffset=alt.YOffset(f"{color_field}:N", sort=list(series_order) if series_order else "ascending"))
    bars = base.mark_bar(height={"band": 0.78}, cornerRadiusTopRight=3, cornerRadiusBottomRight=3,
                         cornerRadiusTopLeft=0)
    text = base.mark_text(align="left", dx=5, fontSize=11).encode(
        text=alt.Text("value:Q", format=value_format), color=alt.value(PALETTE["muted"])
    )
    h = height or max(120, 30 * n_rows + 50)
    return configure_altair_chart((bars + text).properties(height=h))
