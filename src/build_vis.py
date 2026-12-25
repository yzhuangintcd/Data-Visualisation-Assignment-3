#!/usr/bin/env python3
"""Build the interactive page: web/index.html (self-contained, works offline) + web/index.png (default state).

Layout
  [ Low panel ] [ Mid panel ] [ High panel ]  [ Provider ladder ]
  [ Low strip ] [ Mid strip ] [ High strip ]

Interactions (Lecture 13 vocabulary)
  * Focus 1-3 drop-downs ........ colour brushing: choose which 3 companies get a hue, all others grey
  * click a point ............... selection + linking: ladder shows that model at every provider;
                                  the same model is ringed in the panels
  * drag on any strip ........... brushing a time range; points outside it are shadowed (de-emphasised)
  * dot-size chips .............. the size legend is also a filter: isolate one context-window class
  * hover ....................... details on demand

Run:  python src/build_vis.py
"""
import json
import os
import struct
from pathlib import Path

import altair as alt
import pandas as pd
import vl_convert as vlc

from prepare import vendor

ROOT = Path(__file__).resolve().parents[1]
PROC, WEB = ROOT / "data" / "processed", ROOT / "web"

SERIES = ["#257de0", "#f47230", "#00b894"]            # first three validated categorical slots (all-pairs safe)
OTHER_GREY, BAR_GREY, INK, INK_2, GRID = "#b4b4b4", "#d6d2c8", "#16161c", "#6f6f78", "#ebe8e0"
KIND_DARK, KIND_LIGHT = "#8a8680", "#d6d2c8"            # strips: first listing of a model (dark) vs another seller of it (light)
BG = "#fbfaf7"                                         # warm off-white page; chart and page share it
FONT = '"Inter", "Helvetica Neue", "Segoe UI", system-ui, -apple-system, Arial, sans-serif'
OUTNAME = "index"
W, H, H_STRIP, LADDER_W, H_LADDER = 215, 415, 62, 300, 415
NONE = "(none)"

meta = json.loads((PROC / "meta.json").read_text())
df = pd.read_csv(PROC / "listings.csv", parse_dates=["first_seen_week", "last_seen_week"])
lad = pd.read_csv(PROC / "ladder.csv")

NAMED = [d for d in meta["developers"] if d != "Other"]
FOCUS0 = NAMED[:3]
Y_MIN, BAND_TOP, FREE_Y, OFF_Y = meta["y_min"], meta["band_top"], meta["free_band_y"], meta["off_scale_y"]
FIRST = pd.Timestamp(meta["first_week"])
X_DOMAIN = [FIRST - pd.Timedelta(days=20), pd.Timestamp("2026-10-20")]
Y_DOMAIN = [Y_MIN * 0.5, 400]                        # a little room under the off-scale marker so it never touches the strip below
KEY0 = meta["default_ladder_model_key"]

# ---- data shaping -------------------------------------------------------------------------------------------------
# Context window is drawn as three size classes, not a continuous scale: dots scattered over a panel cannot be compared
# finely by area. Listings with no stated context window are hollow rings (class 0), not "small".
CTX_CUTS, CTX_AREA, CTX_NONE_AREA = [32_768, 200_000], {1: 11, 2: 42, 3: 92}, 34
CTX_LABEL = {1: "up to 32K", 2: "33K\u2013200K", 3: "over 200K"}
df["ctx_class"] = pd.cut(df["context_window"], [0, *CTX_CUTS, float("inf")], labels=[1, 2, 3]).astype(float).fillna(0).astype(int)
df["ctx_txt"] = df["context_window"].map(lambda v: "not stated" if pd.isna(v) else f"{v:,.0f} tokens")
df["ctx_area"] = df["ctx_class"].map({0: CTX_NONE_AREA, **CTX_AREA})
CTX_N = df["ctx_class"].value_counts().to_dict()
df["seller"] = df["provider"].map(vendor)
df["off_label"] = df.apply(lambda r: f"${r.input_price:g} \u00b7 off scale" if r.off_scale else "", axis=1)
df["off_name"] = df.apply(lambda r: r.model_name if r.off_scale else "", axis=1)
df["note"] = df.apply(lambda r: "Priced below the axis. By name an image model, listed as chat in the source." if r.off_scale else "", axis=1)
df["off_right"] = df["first_seen_week"] > (X_DOMAIN[0] + 0.6 * (X_DOMAIN[1] - X_DOMAIN[0]))

lad = lad.copy()
meta_cols = df.drop_duplicates("model_key").set_index("model_key")["developer"]
lad["model_label"] = lad["model_name"] + "  (" + lad["developer"] + ")"
lad["spread_label"] = lad.apply(
    lambda r: f"{r.n_providers} sellers; dearest is {r.spread_ratio:.3g}\u00d7 the cheapest" if r.n_providers >= 2 else "1 seller listed", axis=1)
lad["price_txt"] = lad["input_price"].map(lambda v: f"{v:.2f}" if v >= 0.1 else f"{v:.3g}")
lad["label"] = lad["provider"] + "  $" + lad["price_txt"]
lad["side"] = ""
# explicit left-to-right order (price, then name) so ties are deterministic and we know which dot is outermost
lad["x_order"] = lad.sort_values(["model_key", "input_price", "provider"]).groupby("model_key").cumcount().reindex(lad.index)
g = lad.groupby("model_key")["input_price"]
lad.loc[lad["is_extreme"] & (lad["input_price"] == g.transform("min")), "side"] = "low"
lad.loc[lad["is_extreme"] & (lad["input_price"] == g.transform("max")), "side"] = "high"
lad.loc[lad["n_providers"] == 1, "side"] = "low"
# Sellers tied at the cheapest / dearest price share ONE label, on the outermost dot (so labels never stack on each other)
for (_, side), grp in lad[lad["side"] != ""].groupby(["model_key", "side"]):
    if len(grp) < 2:
        continue
    names = grp.sort_values("x_order")["provider"].tolist()
    txt = (", ".join(names) if len(names) == 2 else f"{names[0]} +{len(names) - 1} others") + "  $" + grp["price_txt"].iloc[0]
    keep = grp["x_order"].idxmax() if side == "high" else grp["x_order"].idxmin()
    lad.loc[grp.index, "side"] = ""
    lad.loc[keep, "side"], lad.loc[keep, "label"] = side, txt
lad["phantom"] = False
# Models with one provider have a zero-width price range; invisible helper rows give the scale a span.
single = lad[lad["n_providers"] == 1].copy()
ph = pd.concat([single.assign(input_price=single["input_price"] * 0.6), single.assign(input_price=single["input_price"] * 1.7)])
ph["phantom"], ph["label"], ph["side"], ph["is_extreme"] = True, "", "", False
lad = pd.concat([lad, ph], ignore_index=True)

# ---- parameters (interaction state) -------------------------------------------------------------------------------
focus_params = [
    alt.param(name=f"focus{i + 1}", value=FOCUS0[i]) for i in range(3)
]
# Clicked model: a plain variable param, set by a small click handler in the HTML wrapper (see HTML below).
# (Vega-Lite's own point selection could not be shared across the three layered panels and the ladder.)
picked = alt.param(name="picked", value=KEY0)
IS_PICKED = "datum.model_key === picked"
# Time window: two plain params (ms since epoch, [tsel0, tsel1) ; tsel1 <= tsel0 means "no window"). Set by the drag handler
# and the batch chips in the HTML wrapper, which snap it to whole weeks. (Vega-Lite's interval selection could not be driven
# from the batch chips, and could not snap to weeks.)
tsel0 = alt.param(name="tsel0", value=0)
tsel1 = alt.param(name="tsel1", value=0)
IN_WINDOW = "(tsel1 <= tsel0 || (datum.first_seen_week >= tsel0 && datum.first_seen_week < tsel1))"

ctx = alt.param(name="ctx", value=0)                  # context-window class to isolate; 0 = all
IN_CTX = "(ctx === 0 || datum.ctx_class === ctx)"
IN_VIEW = f"{IN_WINDOW} && {IN_CTX}"

FOCUS_EXPR = ("datum.developer_group === focus1 ? 'F1' : datum.developer_group === focus2 ? 'F2' : "
              "datum.developer_group === focus3 ? 'F3' : 'Other'")


def with_focus(chart):
    return chart.transform_calculate(dev_focus=FOCUS_EXPR).transform_calculate(
        focus_rank="datum.dev_focus === 'Other' ? 0 : 1")


axis_style = dict(gridColor=GRID, domain=False, ticks=False, labelColor=INK_2, titleColor=INK_2, labelPadding=6,
                  labelFontSize=11, titleFontSize=11, titleFontWeight="normal", titlePadding=10)
color = alt.Color(
    "dev_focus:N", scale=alt.Scale(domain=["F1", "F2", "F3", "Other"], range=SERIES + [OTHER_GREY]),
    legend=None)   # the colour legend is the row of coloured drop-downs above the chart (HTML)
size = alt.Size("ctx_area:Q", scale=None, legend=None)   # areas set in CTX_AREA; the legend is the row of dot-size chips (HTML)
ONE = alt.Data(values=[{"k": 0}])                      # one row, so reference lines and labels are drawn once, not once per listing


def y_enc(show_labels):
    return alt.Y("price_plot:Q", scale=alt.Scale(type="log", domain=Y_DOMAIN, nice=False),
                 axis=alt.Axis(title="Input price, $ per 1M tokens (log)" if show_labels else None, labels=show_labels,
                               values=[FREE_Y, 0.01, 0.1, 1, 10, 100],
                               labelExpr=f"datum.value < {BAND_TOP} ? 'free' : '$' + datum.label", **axis_style))


def window_band(height, axis):
    """Light vertical band showing the selected time window (hidden when no window is set)."""
    return (alt.Chart(ONE).transform_filter("tsel1 > tsel0")
            .transform_calculate(a="toDate(tsel0)", b="toDate(tsel1)")
            .mark_rect(color=INK, opacity=0.09)
            .encode(x=alt.X("a:T", scale=alt.Scale(domain=X_DOMAIN), axis=axis), x2=alt.X2("b:T"),
                    y=alt.value(0), y2=alt.value(height)))


def strip_key():
    """Key for the two bar tones, placed in the empty upper-left of the first strip instead of a separate legend row."""
    rows = alt.Data(values=[{"t": "first listing of a model", "c": KIND_DARK, "py": 7}, {"t": "new seller, known model", "c": KIND_LIGHT, "py": 21}])
    b = alt.Chart(rows)
    py = alt.Y("py:Q", scale=None, axis=None)
    return [b.mark_square(size=70, opacity=1, x=8).encode(y=py, fill=alt.Fill("c:N", scale=None, legend=None)),
            b.mark_text(align="left", x=16, fontSize=10, color=INK, stroke=BG, strokeWidth=3).encode(y=py, text="t:N"),
            b.mark_text(align="left", x=16, fontSize=10, color=INK).encode(y=py, text="t:N")]


def tier_column(tier, first_col):
    d = df[df["capability_tier"] == tier]
    lo, mid = meta["tier_cuts"]["low_max"], meta["tier_cuts"]["mid_max"]
    rng = {"Low": f"0–{lo}", "Mid": f"{lo + 1}–{mid}", "High": f"{mid + 1}+"}[tier]
    x_axis = alt.Axis(title=None, labels=False, tickCount="year", **{**axis_style, "gridColor": "transparent"})
    x = alt.X("first_seen_week:T", scale=alt.Scale(domain=X_DOMAIN), axis=x_axis)

    shared = dict(
        x=x, y=y_enc(first_col), size=size,
        opacity=alt.when(f"{IN_VIEW} && datum.focus_rank === 1").then(alt.value(0.8))
        .when(IN_VIEW).then(alt.value(0.3)).otherwise(alt.value(0.04)),
        order=alt.Order("z:Q"),                        # grey below colour, large below small, the picked model on top
        tooltip=[alt.Tooltip("model_name:N", title="Model"), alt.Tooltip("developer:N", title="Company"),
                 alt.Tooltip("seller:N", title="Seller"), alt.Tooltip("input_price:Q", title="Input $/1M", format=",.4g"),
                 alt.Tooltip("ctx_txt:N", title="Context window"),
                 alt.Tooltip("capability_breadth:Q", title="Features (0-9)"),
                 alt.Tooltip("first_seen_week:T", title="First seen")])
    src = (with_focus(alt.Chart()).transform_filter(alt.datum.off_scale == False)  # noqa: E712
           .transform_calculate(z=f"({IS_PICKED} ? 100 : 0) + datum.focus_rank * 10 - datum.ctx_class"))
    pts = src.transform_filter(alt.datum.ctx_class > 0).mark_circle().encode(
        color=color, stroke=alt.when(IS_PICKED).then(alt.value(INK)).otherwise(alt.value(BG)),
        strokeWidth=alt.when(IS_PICKED).then(alt.value(2)).otherwise(alt.value(0.3)), **shared)
    hollow = src.transform_filter(alt.datum.ctx_class == 0).mark_point(filled=False, strokeWidth=1.4, fill="transparent").encode(
        color=color, **shared)
    band = alt.Chart(ONE).mark_rule(strokeDash=[3, 3], color="#d4d0c6").encode(y=alt.datum(BAND_TOP))
    cens = alt.Chart(ONE).mark_rule(strokeDash=[2, 3], color="#a9a59b").encode(
        x=alt.datum(alt.DateTime(year=FIRST.year, month=FIRST.month, date=FIRST.day)))
    # median paid price of whatever is in view (all listings, or the chosen weeks / context class)
    med = (alt.Chart().transform_filter(f"{IN_VIEW} && !datum.is_free").transform_aggregate(m="median(input_price)", n="count()")
           .transform_filter("datum.n > 0").transform_calculate(t="'median $' + format(datum.m, datum.m < 0.1 ? '.2~g' : '.2f')"))
    my = alt.Y("m:Q", scale=alt.Scale(type="log", domain=Y_DOMAIN, nice=False))
    med_line = med.mark_rule(color=INK, strokeWidth=1.3).encode(y=my)
    med_txt = [med.mark_text(align="left", x=4, dy=-8, fontSize=11, fontWeight=700, color=INK, **k).encode(y=my, text="t:N")
               for k in (dict(stroke=BG, strokeWidth=4, strokeJoin="round"), {})]          # first pass is a halo
    off = alt.Chart().transform_filter(alt.datum.off_scale == True).mark_point(  # noqa: E712
        shape="triangle-down", color=INK, filled=False, size=60, strokeWidth=1.5).encode(
        x=x, y=y_enc(first_col),
        tooltip=[alt.Tooltip("model_name:N", title="Model"), alt.Tooltip("seller:N", title="Seller"),
                 alt.Tooltip("off_label:N", title="Price"),
                 alt.Tooltip("first_seen_week:T", title="First seen"),
                 alt.Tooltip("note:N", title="Note")])
    # two-line label: the model's name (it looks like an image model filed under "chat") and its true price
    off_txt = alt.layer(*[
        alt.Chart().transform_filter(alt.datum.off_scale == True).mark_text(  # noqa: E712
            fontSize=10, color=INK, fontWeight=w, align="right", dx=-9, dy=dy, limit=150).encode(
            x=x, y=y_enc(first_col), text=f"{f}:N")
        for f, dy, w in (("off_name", 1, 400), ("off_label", 13, 700))])
    cens_lbl = alt.Chart(ONE).mark_text(align="left", baseline="top", dx=4, fontSize=10, color=INK_2).encode(
        x=alt.datum(alt.DateTime(year=FIRST.year, month=FIRST.month, date=FIRST.day)), y=alt.value(2),
        text=alt.value(f"data starts {FIRST.day} {FIRST:%b %Y}"))
    scatter = alt.layer(window_band(H, x_axis), cens, band, hollow, pts, med_line, *med_txt, off, off_txt, *([cens_lbl] if first_col else []), data=d).properties(
        width=W, height=H, title=alt.TitleParams(
            tier.upper() + " CAPABILITY", anchor="start", fontSize=13, fontWeight=800, color=INK, offset=14,
            subtitle=f"{rng} of 9 features  ·  {meta['tier_counts'][tier]:,} listings", subtitleFontSize=11, subtitleColor=INK_2,
            subtitleFontWeight="normal", subtitlePadding=4))

    strip_axis = alt.Axis(title="First week seen", format="%Y", tickCount="year", **{**axis_style, "gridColor": "transparent"})
    x_strip = alt.X("first_seen_week:T", scale=alt.Scale(domain=X_DOMAIN), axis=strip_axis)
    bars = alt.Chart(d).mark_bar(size=2).encode(
        fill=alt.Fill("entry_kind:N", scale=alt.Scale(domain=["new_model", "extra_seller", "preexisting"],
                                                      range=[KIND_DARK, KIND_LIGHT, KIND_DARK]),
                      legend=None),                   # labelled directly in the first strip, below
        order=alt.Order("kind_order:Q"),
        x=x_strip,
        y=alt.Y("count()", scale=alt.Scale(domain=[0, 220]),
                axis=alt.Axis(title="Listings / week" if first_col else None, labels=first_col, values=[0, 100, 200], **axis_style)),
        tooltip=[alt.Tooltip("first_seen_week:T", title="Week of"), alt.Tooltip("entry_kind:N", title="Entry"),
                 alt.Tooltip("count()", title="Listings")],
    ).transform_filter(IN_CTX).transform_calculate(kind_order="datum.entry_kind === 'extra_seller' ? 1 : 0")
    strip = alt.layer(window_band(H_STRIP, strip_axis), bars, *(strip_key() if first_col else [])).properties(width=W, height=H_STRIP, name=f"strip_{tier.lower()}")
    return alt.vconcat(scatter, strip, spacing=14, bounds="flush")


# ---- provider ladder: follows the clicked model ---------------------------------------------------------------------
def sel(chart):
    return chart.transform_filter(IS_PICKED)


xs = alt.X("provider:N", sort=alt.EncodingSortField("x_order", op="min"),
           axis=alt.Axis(title=None, labelAngle=-90, labelLimit=140, labelFontSize=10, labelColor=INK_2, labelPadding=6,
                         domain=False, ticks=False, grid=True, gridColor=GRID))
ys = alt.Y("input_price:Q", scale=alt.Scale(type="log", nice=False, zero=False, padding=26),
           axis=alt.Axis(title="Input price, $ per 1M tokens (log, own scale)", format="$~g", **axis_style))
tip = [alt.Tooltip("provider:N", title="Seller"), alt.Tooltip("input_price:Q", title="Input $/1M", format=",.4g")]

base = with_focus(sel(alt.Chart(lad)))
phantom = base.transform_filter(alt.datum.phantom == True).mark_point(opacity=0).encode(x=xs, y=ys)  # noqa: E712
visible = base.transform_filter(alt.datum.phantom == False)  # noqa: E712
muted = visible.transform_filter(alt.datum.is_extreme == False).mark_circle(size=70, opacity=0.5).encode(  # noqa: E712
    x=xs, y=ys, color=alt.Color("dev_focus:N", scale=alt.Scale(domain=["F1", "F2", "F3", "Other"], range=SERIES + [OTHER_GREY]),
                                legend=None), tooltip=tip)
strong = visible.transform_filter(alt.datum.is_extreme == True).mark_circle(size=130, color=INK, opacity=1).encode(  # noqa: E712
    x=xs, y=ys, tooltip=tip)
lab_lo = visible.transform_filter(alt.datum.side == "low").mark_text(
    fontSize=11, fontWeight=700, color=INK, align="left", dx=9, dy=-9).encode(x=xs, y=ys, text="label:N")
lab_hi = visible.transform_filter(alt.datum.side == "high").mark_text(
    fontSize=11, fontWeight=700, color=INK, align="right", dx=-9, dy=-9).encode(x=xs, y=ys, text="label:N")
head = sel(alt.Chart(lad)).transform_aggregate(n="count()", groupby=["model_label", "spread_label"])
head1 = head.mark_text(align="left", fontSize=13, fontWeight=700, color=INK, x=0, y=-32, limit=LADDER_W).encode(text="model_label:N")
head2 = head.mark_text(align="left", fontSize=11, color=INK_2, x=0, y=-14, limit=LADDER_W).encode(text="spread_label:N")
# The ladder has no Vega title: its heading and the clicked model's header are text marks stacked ABOVE the plot, so they
# never collide with points and the column does not push the three tier panels down.
head0 = head.mark_text(align="left", fontSize=13, fontWeight=800, color=INK, x=0, y=-54, limit=LADDER_W).encode(
    text=alt.value("SAME MODEL, DIFFERENT SELLERS"))
ladder = alt.layer(phantom, muted, strong, lab_lo, lab_hi, head0, head1, head2).properties(width=LADDER_W, height=H_LADDER)

# ---- assemble --------------------------------------------------------------------------------------------------------
cols = [tier_column(t, i == 0) for i, t in enumerate(meta["tiers"])]
top3 = df["first_seen_week"].value_counts().head(3)
note = "; ".join(f"{d:%Y-%m-%d} ({c})" for d, c in top3.items())
page = (
    alt.hconcat(*cols, ladder, spacing=14)
    .resolve_scale(color="shared")
    .add_params(*focus_params, picked, tsel0, tsel1, ctx)
    .configure(background=BG, font=FONT, padding={"left": 4, "right": 8, "top": 4, "bottom": 4}, view={"stroke": None})
)

spec = page.to_dict()

HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM API prices by capability, time and seller</title>
<style>
  :root {{ --bg: {bg}; --ink: {ink}; --ink2: {ink2}; --line: #e4e0d6; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--ink); font-family: {font}; -webkit-font-smoothing: antialiased; }}
  #page {{ width: 1160px; margin: 0 auto; padding: 14px 24px 8px; background: var(--bg); }}
  .kicker {{ font-size: 11px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: var(--ink2); }}
  h1 {{ margin: 4px 0 6px; font-size: 27px; line-height: 1.1; font-weight: 800; letter-spacing: -.02em; }}
  .dek {{ margin: 0; font-size: 13px; line-height: 1.45; color: var(--ink2); }}
  .controls {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin: 11px 0 4px; }}
  .controls .lbl {{ font-size: 11px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: var(--ink2); margin-right: 4px; }}
  .pill {{ position: relative; display: inline-flex; align-items: center; }}
  .pill i {{ position: absolute; left: 11px; width: 10px; height: 10px; border-radius: 50%; pointer-events: none; }}
  .pill select {{ appearance: none; -webkit-appearance: none; cursor: pointer; font: 600 12.5px/1 {font}; color: var(--ink);
      padding: 8px 30px 8px 29px; border: 1px solid var(--line); border-radius: 999px; background: #fff
      url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6' viewBox='0 0 10 6'%3E%3Cpath d='M1 1l4 4 4-4' fill='none' stroke='%236f6f78' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E")
      no-repeat right 12px center; transition: border-color .15s, box-shadow .15s; }}
  .pill select:hover {{ border-color: #bdb8aa; box-shadow: 0 1px 4px rgba(0,0,0,.06); }}
  .pill select:focus-visible {{ outline: 2px solid var(--ink); outline-offset: 2px; }}
  .pill.static {{ padding: 8px 6px 8px 20px; font: 600 12.5px/1 {font}; color: var(--ink2); }}
  .pill.static i {{ left: 4px; }}
  .controls .sep {{ width: 1px; height: 22px; background: var(--line); margin: 0 6px 0 10px; }}
  .chip {{ cursor: pointer; font: 600 12px/1 {font}; color: var(--ink); background: #fff; border: 1px solid var(--line); border-radius: 999px;
      padding: 8px 10px; transition: border-color .15s, background .15s, color .15s; }}
  .chip:hover {{ border-color: #bdb8aa; }}
  .chip.on {{ background: var(--ink); color: #fff; border-color: var(--ink); }}
  .chip:focus-visible, .clear:focus-visible {{ outline: 2px solid var(--ink); outline-offset: 2px; }}
  .controls.key {{ margin: 8px 0 2px; }}
  .controls.key .chip {{ display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px 6px 10px; min-height: 28px; }}
  .chip svg {{ display: block; }}
  .chip .n, .note {{ font-weight: 400; color: var(--ink2); }}
  .chip.on .n {{ color: #d9d9de; }}
  .note {{ display: inline-flex; align-items: center; gap: 7px; font-size: 12px; margin-left: 8px; }}
  .dek b {{ color: var(--ink); }}
  .dek .clear {{ margin-left: 10px; cursor: pointer; font: 600 12px/1 {font}; color: var(--ink); background: none; border: 0; border-bottom: 1px solid var(--ink2); padding: 0; }}
  #vis g[class*="strip_"] path.background {{ cursor: crosshair; }}
  #vis {{ margin-top: 4px; }}
  #vis details {{ display: none; }}
</style></head><body>
<div id="page">
  <div class="kicker">LLM API pricing &middot; {n_listings:,} chat-model listings &middot; weekly snapshots {first}</div>
  <h1>More capable AI models cost more, but who sells them matters too</h1>
  <p class="dek" id="dek"></p>
  <p class="dek"><b>Capability</b> = how many of 9 features a listing supports: vision, PDF, audio in, audio out, video, reasoning, function calling, web search, computer use.</p>
  <div class="controls" id="controls"><span class="lbl">Highlight</span></div>
  <div class="controls key" id="sizes"><span class="lbl">Dot size = context window (tokens)</span></div>
  <div id="vis"></div>
</div>
<script>{bundle}</script>
<script>
  const spec = {spec};
  const SERIES = {series}, OPTIONS = {options}, START = {start};
  const ROWS = {rows};                 // [week start ms, input price or null if free, seller, entry kind, context class]
  const BATCHES = {batches};           // busiest entry weeks: {{t, n, vendor, share, newModel, extra}}
  const X0MS = {d0}, X1MS = {d1}, FIRSTW = {firstw}, LASTW = {lastw}, WEEK = 7 * 864e5;
  const DEK = "Each dot is one model at one seller, placed by the week it first appeared and its price. Click a dot to compare its sellers; drag across a bar strip to pick weeks.";
  const CTX = {ctx};                   // [class, label, dot area in px^2, listings]
  const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  vegaEmbed("#vis", spec, {{renderer: "svg", actions: false}}).then(function (res) {{
    const view = res.view;
    // Colour legend + control in one: each pill is a drop-down whose dot is that slot's colour.
    const ctl = document.getElementById("controls");
    SERIES.forEach(function (col, i) {{
      const lab = document.createElement("label"); lab.className = "pill";
      const dot = document.createElement("i"); dot.style.background = col;
      const sel = document.createElement("select"); sel.id = "focus" + (i + 1); sel.setAttribute("aria-label", "Highlight company " + (i + 1));
      OPTIONS.forEach(function (o) {{ const op = document.createElement("option"); op.value = op.textContent = o; sel.appendChild(op); }});
      sel.value = START[i];
      sel.addEventListener("change", function () {{ view.signal("focus" + (i + 1), sel.value).run(); }});
      lab.appendChild(dot); lab.appendChild(sel); ctl.appendChild(lab);
    }});
    const other = document.createElement("span"); other.className = "pill static";
    other.innerHTML = '<i style="background:{grey}"></i>others'; ctl.appendChild(other);
    const sep = document.createElement("span"); sep.className = "sep"; ctl.appendChild(sep);
    const blab = document.createElement("span"); blab.className = "lbl"; blab.textContent = "Busy weeks"; ctl.appendChild(blab);
    const fmt = function (ms, withYear) {{ const d = new Date(ms); return d.getUTCDate() + " " + MON[d.getUTCMonth()] + (withYear ? " " + d.getUTCFullYear() : ""); }};
    const chips = BATCHES.map(function (b) {{
      const c = document.createElement("button"); c.className = "chip"; c.type = "button";
      const d = new Date(b.t);   // year only when it is not 2026, to keep the chips short
      c.textContent = d.getUTCDate() + " " + MON[d.getUTCMonth()] + (d.getUTCFullYear() === 2026 ? "" : " '" + String(d.getUTCFullYear()).slice(2)) + " \u00b7 " + b.n;
      c.title = b.n + " listings: " + b.newModel + " first listings of a model, " + b.extra + " new sellers of known models; " + Math.round(b.share * 100) + "% from " + b.vendor;
      c.addEventListener("click", function () {{ const w = Math.round((b.t - FIRSTW) / WEEK); (c.classList.contains("on")) ? setWindow(null) : setWindow(w, w); }});
      ctl.appendChild(c); return c;
    }});

    // Dot-size legend + filter in one: each chip shows the dot at its true size; click to isolate that class.
    const circ = function (area, hollow, ring) {{ const r = Math.sqrt(area / Math.PI), w = 2 * r + 4;
      return '<svg width="' + w + '" height="' + w + '" aria-hidden="true"><circle cx="' + w / 2 + '" cy="' + w / 2 + '" r="' + r + '" fill="' + (hollow ? "none" : "#8f8f97") + '" stroke="' + (ring ? "{ink}" : hollow ? "#8f8f97" : "none") + '" stroke-width="' + (ring ? 2 : 1.4) + '"/></svg>'; }};
    const sizes = document.getElementById("sizes");
    const sizeChips = CTX.slice(1).map(function (c) {{
      const b = document.createElement("button"); b.className = "chip"; b.type = "button"; b.setAttribute("aria-pressed", "false");
      b.innerHTML = circ(c[2]) + "<span>" + c[1] + ' <span class="n">\u00b7 ' + c[3].toLocaleString() + "</span></span>";
      b.title = "Show only listings with a context window of " + c[1] + " tokens";
      b.addEventListener("click", function () {{ setCtx(ctxSel === c[0] ? 0 : c[0]); }});
      sizes.appendChild(b); return b;
    }});
    const none = document.createElement("span"); none.className = "note"; none.innerHTML = circ(CTX[0][2], true) + "not stated \u00b7 " + CTX[0][3]; sizes.appendChild(none);
    const sep2 = document.createElement("span"); sep2.className = "sep"; sizes.appendChild(sep2);
    const ringed = document.createElement("span"); ringed.className = "note"; ringed.style.marginLeft = "0"; ringed.innerHTML = circ(60, false, true) + "ringed = the model in the right-hand chart"; sizes.appendChild(ringed);
    let ctxSel = 0;
    function setCtx(c) {{
      ctxSel = c; view.signal("ctx", c).run();
      sizeChips.forEach(function (b, i) {{ b.classList.toggle("on", c === i + 1); b.setAttribute("aria-pressed", String(c === i + 1)); }});
      readout();
    }}
    window.setCtx = setCtx;

    // ---- time window: drag across any strip (snaps to whole weeks); chips and the readout use the same state
    const dek = document.getElementById("dek"); dek.textContent = DEK;
    let win = null;                                                   // [first week index, last week index] or null
    function setWindow(w0, w1) {{
      win = (w0 == null) ? null : [Math.min(w0, w1), Math.max(w0, w1)];
      view.signal("tsel0", win ? FIRSTW + win[0] * WEEK : 0).signal("tsel1", win ? FIRSTW + (win[1] + 1) * WEEK : 0).run();
      BATCHES.forEach(function (b, i) {{ const w = Math.round((b.t - FIRSTW) / WEEK); chips[i].classList.toggle("on", !!win && win[0] === w && win[1] === w); }});
      readout();
    }}
    function readout() {{
      if (!win && !ctxSel) {{ dek.textContent = DEK; return; }}
      const w = win || [0, Math.round((LASTW - FIRSTW) / WEEK)], t0 = FIRSTW + w[0] * WEEK, t1 = FIRSTW + (w[1] + 1) * WEEK, nw = w[1] - w[0] + 1;
      const sel = ROWS.filter(function (r) {{ return r[0] >= t0 && r[0] < t1 && (!ctxSel || r[4] === ctxSel); }});
      const n = sel.length, entered = sel.filter(function (r) {{ return r[3] !== "preexisting"; }});
      const paid = sel.map(function (r) {{ return r[1]; }}).filter(function (v) {{ return v !== null; }}).sort(function (a, b) {{ return a - b; }});
      const med = paid.length ? (paid.length % 2 ? paid[(paid.length - 1) / 2] : (paid[paid.length / 2 - 1] + paid[paid.length / 2]) / 2) : null;
      const cnt = {{}}; sel.forEach(function (r) {{ cnt[r[2]] = (cnt[r[2]] || 0) + 1; }});
      const top = Object.keys(cnt).sort(function (a, b) {{ return cnt[b] - cnt[a]; }})[0];
      const weeks = !win ? "" : nw === 1 ? "week of " + fmt(t0, true) : fmt(t0, new Date(t0).getUTCFullYear() !== new Date(t1 - WEEK).getUTCFullYear()) + " \u2013 " + fmt(t1 - WEEK, true) + " (" + nw + " weeks)";
      const when = [weeks, ctxSel ? "context " + CTX[ctxSel][1] : ""].filter(Boolean).join(", ");
      const price = med === null ? "" : " \u00b7 median paid input $" + (med >= 1 ? med.toFixed(2) : med.toPrecision(2));
      const newPct = entered.length ? Math.round(100 * entered.filter(function (r) {{ return r[3] === "new_model"; }}).length / entered.length) : 0;
      dek.innerHTML = "<b>" + when + ":</b> " + n.toLocaleString() + " listings" + (n ? " \u00b7 " + newPct + "% first listing of a model, " + (100 - newPct) + "% new seller of a known model" + price + " \u00b7 most from " + top + " (" + Math.round(100 * cnt[top] / n) + "%)" : "") +
        ' <button class="clear" type="button">Clear</button>';
      dek.querySelector(".clear").addEventListener("click", function () {{ setCtx(0); setWindow(null); }});
    }}
    let drag = null;
    const stripRect = function (x, y) {{
      for (const g of document.querySelectorAll('#vis g[class*="strip_"]')) {{
        if (!/strip_(low|mid|high)_group/.test(g.getAttribute("class"))) continue;
        const r = g.querySelector("path.background").getBoundingClientRect();
        if (x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) return r;
      }}
      return null;
    }};
    const weekAt = function (r, x) {{
      const t = X0MS + (Math.min(Math.max(x, r.left), r.right) - r.left) / r.width * (X1MS - X0MS);
      return Math.min(Math.max(Math.floor((t - FIRSTW) / WEEK), 0), Math.round((LASTW - FIRSTW) / WEEK));
    }};
    document.getElementById("vis").addEventListener("mousedown", function (e) {{
      const r = stripRect(e.clientX, e.clientY); if (!r) return;
      const w = weekAt(r, e.clientX); drag = {{r: r, w: w}}; setWindow(w, w); e.preventDefault();
    }});
    window.addEventListener("mousemove", function (e) {{ if (drag) setWindow(drag.w, weekAt(drag.r, e.clientX)); }});
    window.addEventListener("mouseup", function () {{ drag = null; }});
    document.getElementById("vis").addEventListener("dblclick", function (e) {{ if (stripRect(e.clientX, e.clientY)) setWindow(null); }});
    window.setWindow = setWindow;

    // Click a point in any panel -> the ladder and the highlight ring follow that model.
    view.addEventListener("click", function (event, item) {{
      const d = item && item.datum;
      if (d && d.model_key && !d.phantom) {{ view.signal("picked", d.model_key).run(); }}
    }});
    view.addEventListener("mouseover", function (event, item) {{
      const d = item && item.datum;
      view.container().style.cursor = (d && d.model_key && !d.phantom && item.mark.marktype === "symbol") ? "pointer" : "default";
    }});
    const svg = document.querySelector("#vis svg");                // page is exactly as wide as the chart
    if (svg) {{ document.getElementById("page").style.width = (svg.getBoundingClientRect().width + 48) + "px"; }}
    window.vizView = view;
  }});
</script></body></html>"""
WEB.mkdir(exist_ok=True)
html = HTML.format(bundle=vlc.javascript_bundle(), spec=json.dumps(spec), bg=BG, ink=INK, ink2=INK_2, font=FONT,
                   series=json.dumps(SERIES), options=json.dumps(NAMED + [NONE]), start=json.dumps(FOCUS0), grey=OTHER_GREY,
                   n_listings=len(df), first=f"{FIRST.day} {FIRST:%b %Y} to {pd.Timestamp(meta['last_week']).day} {pd.Timestamp(meta['last_week']):%b %Y}", ctx=json.dumps([[0, "not stated", CTX_NONE_AREA, CTX_N[0]]] + [[k, CTX_LABEL[k], CTX_AREA[k], CTX_N[k]] for k in (1, 2, 3)]), note=note,
                   rows=json.dumps([[int(w.value // 10**6), None if free else float(pr), vendor(prov), kind, cx] for w, pr, free, prov, kind, cx in
                                    zip(df["first_seen_week"], df["input_price"], df["is_free"], df["provider"], df["entry_kind"], df["ctx_class"])]),
                   batches=json.dumps([{"t": int(pd.Timestamp(b["week"]).value // 10**6), "n": b["n"], "vendor": b["top_vendor"],
                                        "share": b["top_share"], "newModel": b["new_model"], "extra": b["extra_seller"]}
                                       for b in meta["batches"][:3]]),
                   d0=int(X_DOMAIN[0].value // 10**6), d1=int(X_DOMAIN[1].value // 10**6),
                   firstw=int(FIRST.value // 10**6), lastw=int(pd.Timestamp(meta["last_week"]).value // 10**6))
(WEB / f"{OUTNAME}.html").write_text(html, encoding="utf-8")
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "index.html").write_text(html, encoding="utf-8")       # the copy GitHub Pages serves

# Screenshot of the whole page in its default state (for the report). Falls back to a chart-only PNG without Playwright.
try:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        br = pw.chromium.launch(executable_path=os.environ.get("CHROME_PATH") or None, headless=True)
        pg = br.new_page(viewport={"width": 1300, "height": 1000}, device_scale_factor=2)
        pg.goto((WEB / f"{OUTNAME}.html").as_uri()); pg.wait_for_selector("svg .mark-symbol", timeout=30000); pg.wait_for_timeout(800)
        pg.locator("#page").screenshot(path=str(WEB / f"{OUTNAME}.png"))
        br.close()
except Exception as e:                                         # noqa: BLE001
    print("playwright screenshot unavailable (", e, ") - writing chart-only PNG")
    (WEB / f"{OUTNAME}.png").write_bytes(vlc.vegalite_to_png(spec, scale=2))
w, h = struct.unpack(">II", (WEB / f"{OUTNAME}.png").read_bytes()[16:24])
print(f"wrote {WEB / (OUTNAME + '.html')} and {OUTNAME}.png  ({w // 2}x{h // 2}px, aspect {w / h:.2f}; A4 landscape = 1.41)")