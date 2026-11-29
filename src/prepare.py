#!/usr/bin/env python3
"""Prepare the data for the LLM API pricing visualisation (chat models only).

Reads  data/raw/ai_models_2026.csv          (catalogue snapshot: one row per listing)
       data/raw/ai_model_price_history.csv  (weekly snapshots, used for entry/exit)

Writes data/processed/
    listings.csv  one row per chat listing with a price (feeds the tier facets)
    ladder.csv    one row per (model, provider) for models sold by >= 2 providers
    weekly.csv    active / entered / exited chat listings per week (timeline strip)
    meta.json     constants the visualisation needs (colours order, free-band y, ...)

Usage (from anywhere):
    python src/prepare.py
    python src/prepare.py --cuts 1,4        # alternative tier cut-points (sensitivity check)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Nine functional flags. The three excluded flags (prompt_caching, response_schema,
# system_messages) describe the API surface, not what the model can do.
FUNCTIONAL_FLAGS = [
    "supports_vision",
    "supports_pdf_input",
    "supports_audio_input",
    "supports_audio_output",
    "supports_video_input",
    "supports_reasoning",
    "supports_function_calling",
    "supports_web_search",
    "supports_computer_use",
]
TIER_LABELS = ["Low", "Mid", "High"]
N_DEVELOPERS = 8                 # named developers; everything else -> "Other" (grey)
NOT_A_DEVELOPER = {"Other", "Unknown"}   # never promoted to a named hue
# Price axis (log). The bottom of the axis is an "off-price" zone (elision, Lecture 10): free listings sit
# in a labelled band, and any paid listing below BAND_TOP is drawn as an off-scale marker (true price kept).
Y_MIN, BAND_TOP, FREE_Y, OFF_Y = 0.004, 0.0095, 0.0062, 0.0045


def parse_args():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=root / "data" / "raw")
    p.add_argument("--out", type=Path, default=root / "data" / "processed")
    p.add_argument(
        "--cuts", default="1,3",
        help="upper bounds (inclusive) of the Low and Mid tiers on the 0-9 capability count "
             "(default 1,3 -> Low 0-1, Mid 2-3, High 4+)",
    )
    return p.parse_args()


def build_listings(cat, hist_chat, cuts, notes):
    """Catalogue chat listings + derived attributes."""
    cat = cat[cat["mode"] == "chat"].copy()
    dup = cat["model_id"].duplicated().sum()
    if dup:
        notes.append(f"dropped {dup} duplicate model_id rows in the catalogue")
        cat = cat.drop_duplicates("model_id")

    # Derived: capability breadth and tier (ordinal)
    flags = cat[FUNCTIONAL_FLAGS].fillna(False).astype(bool)
    cat["capability_breadth"] = flags.sum(axis=1).astype(int)
    lo, mid = cuts
    cat["capability_tier"] = pd.cut(
        cat["capability_breadth"], bins=[-1, lo, mid, len(FUNCTIONAL_FLAGS)], labels=TIER_LABELS
    ).astype(str)
    cat["tier_order"] = cat["capability_tier"].map({t: i for i, t in enumerate(TIER_LABELS)})

    # Derived: developer hue group (top N named developers + Other)
    counts = cat["developer"].value_counts()
    top = [d for d in counts.index if d not in NOT_A_DEVELOPER][:N_DEVELOPERS]
    cat["developer_group"] = np.where(cat["developer"].isin(top), cat["developer"], "Other")
    cat["model_key"] = cat["developer"] + "|" + cat["model_name"]

    # Time: first/last week seen in the history (left-censored at the first snapshot)
    seen = hist_chat.groupby("model_id")["week_start"].agg(first_seen_week="min", last_seen_week="max")
    cat = cat.merge(seen, left_on="model_id", right_index=True, how="left")
    cat["first_listed_week"] = pd.to_datetime(cat["first_listed_week"])
    n_nohist = cat["first_seen_week"].isna().sum()
    if n_nohist:
        notes.append(f"{n_nohist} catalogue chat listings are absent from the history; "
                     "first_listed_week from the catalogue is used for them")
    cat["first_seen_week"] = cat["first_seen_week"].fillna(cat["first_listed_week"])
    agree = (cat["first_seen_week"] == cat["first_listed_week"]).mean()
    notes.append(f"first_listed_week agrees with history for {agree:.1%} of listings")

    # Consistency: catalogue price vs. price in the final history week
    final_week = hist_chat["week_start"].max()
    last = hist_chat[hist_chat["week_start"] == final_week].set_index("model_id")["input_price_per_1m_tokens"]
    j = cat.set_index("model_id")["input_price_per_1m_tokens"].to_frame("cat").join(last.rename("hist"), how="inner").dropna()
    if len(j):
        notes.append(f"catalogue price equals final-week history price for "
                     f"{np.isclose(j['cat'], j['hist']).mean():.1%} of {len(j)} comparable listings")

    return cat


def finalise_listings(cat, notes):
    """Apply plotting rules: drop missing price, place free models in their own band."""
    n0 = len(cat)
    cat = cat[cat["input_price_per_1m_tokens"].notna()].copy()
    notes.append(f"dropped {n0 - len(cat)} listings with no input price ({(n0 - len(cat)) / n0:.1%})")

    cat["input_price"] = cat["input_price_per_1m_tokens"]
    cat["is_free"] = cat["input_price"] == 0
    cat["off_scale"] = (~cat["is_free"]) & (cat["input_price"] < BAND_TOP)
    cat["price_plot"] = np.where(cat["is_free"], FREE_Y, np.where(cat["off_scale"], OFF_Y, cat["input_price"]))
    notes.append(f"{int(cat['off_scale'].sum())} paid listing(s) priced below ${BAND_TOP} drawn as off-scale marker(s): "
                 + ", ".join(f"{n} (${p:g})" for n, p in cat.loc[cat['off_scale'], ['model_name', 'input_price']].values))
    free_y = FREE_Y

    cat["context_window"] = cat["max_input_tokens"]
    cat["context_missing"] = cat["context_window"].isna()
    notes.append(f"{cat['context_missing'].sum()} listings have no context window (drawn at the minimum size)")

    cols = [
        "model_id", "model_key", "model_name", "developer", "developer_group", "provider",
        "capability_breadth", "capability_tier", "tier_order",
        "first_seen_week", "last_seen_week",
        "input_price", "price_plot", "is_free", "off_scale",
        "output_price_per_1m_tokens", "context_window", "context_missing",
    ]
    out = cat[cols].rename(columns={"output_price_per_1m_tokens": "output_price"})
    return out, free_y


def vendor(provider):
    """Collapse API routes of one vendor into one seller, so the ladder does not count a vendor as competing with itself.
    bedrock / bedrock_converse / bedrock_mantle are three routes into AWS Bedrock (the same model differs by ~1.2x between
    two of them); azure / azure_ai are Microsoft; vertex_ai* are Google Vertex AI. 'gemini' (AI Studio) stays separate."""
    if provider.startswith("bedrock"):
        return "bedrock"
    if provider.startswith("vertex_ai"):
        return "vertex_ai"
    if provider in ("azure", "azure_ai"):
        return "azure"
    return provider


def build_ladder(listings, notes):
    """Same model, different sellers: lowest current input price per (model, vendor)."""
    paid = listings[(~listings["is_free"]) & listings["model_name"].notna()].copy()
    paid["provider"] = paid["provider"].map(vendor)
    per_provider = (
        paid.groupby(["model_key", "model_name", "developer", "developer_group", "provider"], as_index=False)
        ["input_price"].min()
    )
    ladder = per_provider.copy()
    g = ladder.groupby("model_key")["input_price"]
    ladder["n_providers"] = ladder.groupby("model_key")["provider"].transform("nunique")
    ladder["spread_ratio"] = g.transform("max") / g.transform("min")
    ladder["is_extreme"] = (ladder["n_providers"] >= 2) & (
        (ladder["input_price"] == g.transform("min")) | (ladder["input_price"] == g.transform("max")))
    ladder = ladder.sort_values(["n_providers", "spread_ratio", "model_key", "input_price"],
                                ascending=[False, False, True, True])
    notes.append(f"ladder: {ladder['model_key'].nunique()} models ({(ladder.groupby('model_key')['provider'].first().index.size)} total, "
                 f"{int((ladder.groupby('model_key')['n_providers'].first() >= 2).sum())} with >= 2 providers); "
                 f"free listings excluded: no log position")
    return ladder


def classify_entries(listings, first_week, notes):
    """Derived attribute `entry_kind` for each currently listed listing, by the week it first appears:
       preexisting  = already there in the first snapshot (left-censored, entry date unknown)
       new_model    = the first listing of this model (developer|model name) among currently listed models
       extra_seller = another seller adding a model that was already listed
    Caveat: models whose earliest listing was later delisted are not in the catalogue, so a surviving listing can be
    counted as new_model when an earlier (since delisted) seller existed."""
    model_first = listings.groupby("model_key")["first_seen_week"].transform("min")
    kind = np.where(listings["first_seen_week"] == first_week, "preexisting",
                    np.where(listings["first_seen_week"] == model_first, "new_model", "extra_seller"))
    out = listings.assign(entry_kind=kind)
    vc = out["entry_kind"].value_counts()
    notes.append("entry_kind: " + ", ".join(f"{k} {vc.get(k, 0):,}" for k in ("new_model", "extra_seller", "preexisting")))
    return out


def find_batches(listings, n=5):
    """The n busiest entry weeks (excluding the first snapshot) with the seller that supplied most of each batch."""
    e = listings[listings["entry_kind"] != "preexisting"].copy()
    e["vendor"] = e["provider"].map(vendor)
    out = []
    for week, g in e.groupby("first_seen_week"):
        top = g["vendor"].value_counts()
        out.append({"week": week.strftime("%Y-%m-%d"), "n": int(len(g)), "top_vendor": top.index[0],
                    "top_share": round(float(top.iloc[0] / len(g)), 2),
                    "new_model": int((g["entry_kind"] == "new_model").sum()),
                    "extra_seller": int((g["entry_kind"] == "extra_seller").sum())})
    return sorted(out, key=lambda b: -b["n"])[:n]


def build_weekly(hist, hist_chat):
    """Active / entered / exited chat listings per week, on the complete weekly grid."""
    grid = pd.date_range(hist["week_start"].min(), hist["week_start"].max(), freq="7D")
    present = set(hist["week_start"].unique())
    first = hist_chat.groupby("model_id")["week_start"].min()
    last = hist_chat.groupby("model_id")["week_start"].max()
    final_week = hist["week_start"].max()

    weekly = pd.DataFrame(index=grid)
    weekly.index.name = "week_start"
    weekly["active"] = hist_chat.groupby("week_start")["model_id"].nunique()
    weekly["entered"] = first.value_counts()
    weekly["exited"] = (last[last < final_week] + pd.Timedelta(days=7)).value_counts()
    weekly[["entered", "exited"]] = weekly[["entered", "exited"]].fillna(0).astype(int)
    weekly["snapshot_missing"] = [d not in present for d in grid]
    weekly.loc[weekly["snapshot_missing"], "active"] = np.nan   # unknown, not zero
    weekly["left_censored"] = weekly.index == grid[0]           # first snapshot: pre-existing listings
    return weekly.reset_index(), [d.strftime("%Y-%m-%d") for d in grid if d not in present]


def main():
    args = parse_args()
    cuts = tuple(int(x) for x in args.cuts.split(","))
    assert len(cuts) == 2 and 0 <= cuts[0] < cuts[1] < len(FUNCTIONAL_FLAGS), "--cuts must be like 1,3"
    notes = []

    hist = pd.read_csv(args.raw / "ai_model_price_history.csv", parse_dates=["week_start"])
    cat = pd.read_csv(args.raw / "ai_models_2026.csv")
    hist_chat = hist[hist["mode"] == "chat"]

    listings_all = build_listings(cat, hist_chat, cuts, notes)
    listings, free_y = finalise_listings(listings_all, notes)
    weekly, missing_weeks = build_weekly(hist, hist_chat)
    listings = classify_entries(listings, weekly["week_start"].iloc[0], notes)
    batches = find_batches(listings)
    ladder = build_ladder(listings, notes)
    notes.append(f"history has {len(missing_weeks)} missing weekly snapshots: {', '.join(missing_weeks) or 'none'}")

    # Developer order drives the hue legend: by listing count, "Other" last.
    dev_counts = listings.loc[listings["developer_group"] != "Other", "developer_group"].value_counts()
    developers = list(dev_counts.index) + ["Other"]
    tier_counts = listings["capability_tier"].value_counts().reindex(TIER_LABELS).to_dict()

    default_key = ladder.iloc[0]["model_key"] if len(ladder) else None
    meta = {
        "tiers": TIER_LABELS,
        "tier_cuts": {"low_max": cuts[0], "mid_max": cuts[1]},
        "tier_counts": tier_counts,
        "functional_flags": FUNCTIONAL_FLAGS,
        "developers": developers,
        "free_band_y": free_y,
        "y_min": Y_MIN, "band_top": BAND_TOP, "off_scale_y": OFF_Y,
        "first_week": weekly["week_start"].iloc[0].strftime("%Y-%m-%d"),
        "last_week": weekly["week_start"].iloc[-1].strftime("%Y-%m-%d"),
        "default_ladder_model_key": default_key,
        "n_listings": int(len(listings)),
        "n_ladder_models": int(ladder["model_key"].nunique()),
        "n_multi_provider_models": int((ladder.groupby("model_key")["n_providers"].first() >= 2).sum()),
        "missing_snapshot_weeks": missing_weeks,
        "batches": batches,
        "notes": notes,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    listings.to_csv(args.out / "listings.csv", index=False, date_format="%Y-%m-%d")
    ladder.to_csv(args.out / "ladder.csv", index=False)
    weekly.to_csv(args.out / "weekly.csv", index=False, date_format="%Y-%m-%d")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))

    # Sanity checks: fail loudly rather than ship a silently broken file.
    assert listings["model_id"].is_unique
    assert listings["capability_tier"].isin(TIER_LABELS).all()
    assert (listings["price_plot"] >= Y_MIN).all()
    assert set(listings["developer_group"]) <= set(developers)

    print(f"wrote {args.out}")
    print(f"  listings.csv  {len(listings):>6} rows   tiers {tier_counts}")
    print(f"  ladder.csv    {len(ladder):>6} rows   ({meta['n_ladder_models']} models, {meta['n_multi_provider_models']} with >= 2 providers)")
    print(f"  weekly.csv    {len(weekly):>6} rows")
    print(f"  developers (hue order): {developers}")
    print(f"  free band y = {free_y};  default ladder model = {default_key}")
    for n in notes:
        print("  -", n)


if __name__ == "__main__":
    main()