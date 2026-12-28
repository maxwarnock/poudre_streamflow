"""
Cache la Poudre River streamflow trends
USGS gage 06752000 / Colorado DWR station CLAFTCCO:
Cache la Poudre River at Mouth of Canyon, near Fort Collins, CO

What it does
1. Downloads daily mean discharge (cfs). USGS publishes this gage only through
   2007, so later years come from the Colorado Division of Water Resources
   (CDSS REST services), which operates the gage. Where both sources have the
   same day, USGS is used and the two are compared as a check.
2. Summarizes each water year (Oct 1 - Sep 30) with three metrics:
   - mean annual flow
   - 7-day minimum flow (low flow)
   - center of timing: the day of the water year when half of the year's
     flow has passed (an earlier date usually means earlier snowmelt)
3. Tests each metric for a trend with the Mann-Kendall test and Sen's slope.
4. Saves a summary table (CSV) and a three-panel figure (PNG).

Setup (once, in your conda environment):
    pip install dataretrieval pymannkendall pandas matplotlib

Run:
    python poudre_streamflow_trends.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymannkendall as mk

SITE = "USGS-06752000"
DWR_ABBREV = "CLAFTCCO"
DWR_URL = "https://dwr.state.co.us/Rest/GET/api/v2/surfacewater/surfacewatertsday/"
START_WY = 1951          # first water year to analyze
END_WY = 2025            # last complete water year
MIN_DAYS = 355           # skip water years with too many missing days


def download_daily_flow(site, start_wy, end_wy):
    """Daily mean discharge (cfs) as a pandas Series indexed by date."""
    from dataretrieval import waterdata

    df, _ = waterdata.get_daily(
        monitoring_location_id=site,
        parameter_code="00060",      # discharge, cfs
        statistic_id="00003",        # daily mean
        time=[f"{start_wy - 1}-10-01", f"{end_wy}-09-30"],
    )
    if df.empty:
        raise RuntimeError("No data returned. Check the site ID or try again later.")
    q = df[["time", "value"]].copy()
    q["time"] = pd.to_datetime(q["time"]).dt.tz_localize(None)
    q = q.dropna().drop_duplicates("time").set_index("time")["value"].astype(float)
    return q.sort_index()


def download_dwr_daily_flow(abbrev, start_wy, end_wy):
    """Daily mean discharge (cfs) from Colorado DWR as a pandas Series."""
    import requests

    params = {
        "format": "json",
        "dateFormat": "dateOnly",
        "abbrev": abbrev,
        "min-measDate": f"10/01/{start_wy - 1}",
        "max-measDate": f"09/30/{end_wy}",
        "pageSize": 50000,
    }
    resp = requests.get(DWR_URL, params=params, timeout=120)
    resp.raise_for_status()
    rows = resp.json().get("ResultList", [])
    if not rows:
        raise RuntimeError(f"Colorado DWR returned no data for {abbrev}.")
    df = pd.DataFrame(rows)
    if "measType" in df and df["measType"].nunique() > 1:
        flow_types = [t for t in df["measType"].unique()
                      if "flow" in str(t).lower() or "dischrg" in str(t).lower()]
        df = df[df["measType"] == flow_types[0]]
        print(f"  DWR measurement type used: {flow_types[0]}")
    date_col = "measDate" if "measDate" in df else [c for c in df if "date" in c.lower()][0]
    q = pd.Series(pd.to_numeric(df["value"], errors="coerce").values,
                  index=pd.to_datetime(df[date_col]).dt.tz_localize(None).dt.normalize())
    return q.dropna().groupby(level=0).mean().sort_index()


def combine_sources(usgs, dwr):
    """USGS where available, DWR for the remaining days; prints an overlap check."""
    overlap = usgs.index.intersection(dwr.index)
    if len(overlap):
        diff = (usgs[overlap] - dwr[overlap]).abs()
        pct = (diff / usgs[overlap].clip(lower=1)).median() * 100
        print(f"  Overlap check: {len(overlap):,} shared days, median difference "
              f"{diff.median():.1f} cfs ({pct:.1f}%)")
    combined = pd.concat([usgs, dwr[~dwr.index.isin(usgs.index)]]).sort_index()
    source = pd.Series("USGS", index=combined.index)
    source[~combined.index.isin(usgs.index)] = "DWR"
    return combined, source


def water_year(index):
    return index.year + (index.month >= 10).astype(int)


def center_of_timing(flow):
    """Day of the water year (1 = Oct 1) when cumulative flow passes 50%."""
    cumulative = flow.cumsum()
    half = cumulative.iloc[-1] / 2
    day_reached = cumulative.index[cumulative >= half][0]
    start = pd.Timestamp(year=flow.index[0].year if flow.index[0].month >= 10
                         else flow.index[0].year - 1, month=10, day=1)
    return (day_reached - start).days + 1


def summarize_by_water_year(q, source=None):
    rows = []
    for wy, flow in q.groupby(water_year(q.index)):
        if len(flow) < MIN_DAYS:
            continue
        rows.append({
            "water_year": wy,
            "days": len(flow),
            "source": (source[flow.index].mode()[0] if source is not None else "USGS"),
            "mean_flow_cfs": flow.mean(),
            "min_7day_cfs": flow.rolling(7).mean().min(),
            "center_of_timing_day": center_of_timing(flow),
        })
    return pd.DataFrame(rows).set_index("water_year")


def trend_table(annual):
    out = []
    for col, label, unit in [
        ("mean_flow_cfs", "Mean annual flow", "cfs per decade"),
        ("min_7day_cfs", "7-day low flow", "cfs per decade"),
        ("center_of_timing_day", "Center of timing", "days per decade"),
    ]:
        result = mk.original_test(annual[col])
        out.append({
            "metric": label,
            "trend": result.trend,
            "p_value": round(result.p, 4),
            "sen_slope": round(result.slope * 10, 2),
            "units": unit,
        })
    return pd.DataFrame(out)


def plot(annual, trends, path):
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    specs = [
        ("mean_flow_cfs", "Mean annual flow (cfs)"),
        ("min_7day_cfs", "7-day minimum flow (cfs)"),
        ("center_of_timing_day", "Center of timing\n(day of water year)"),
    ]
    years = annual.index.values
    for ax, (col, ylabel), (_, row) in zip(axes, specs, trends.iterrows()):
        ax.plot(years, annual[col], marker="o", ms=3, lw=1, color="#2b6cb0")
        result = mk.original_test(annual[col])
        x = np.arange(len(years))
        ax.plot(years, result.intercept + result.slope * x, color="#c05621",
                lw=2, label=f"Sen's slope: {row.sen_slope} {row.units} "
                            f"(p = {row.p_value})")
        if years.max() >= 2020:
            ax.axvline(2020, color="gray", ls="--", lw=1)
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right", fontsize=9, frameon=False)
        ax.grid(alpha=0.3)
    note = "; dashed line = 2020 Cameron Peak Fire" if years.max() >= 2020 else ""
    axes[0].set_title("Cache la Poudre River at Mouth of Canyon (USGS 06752000 / DWR CLAFTCCO)\n"
                      f"Water years {years.min()}-{years.max()}{note}")
    axes[-1].set_xlabel("Water year")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    print(f"Downloading daily flow for {SITE} from USGS...")
    usgs = download_daily_flow(SITE, START_WY, END_WY)
    print(f"  USGS: {len(usgs):,} days, {usgs.index.min().date()} to {usgs.index.max().date()}")

    print(f"Downloading daily flow for {DWR_ABBREV} from Colorado DWR...")
    try:
        dwr = download_dwr_daily_flow(DWR_ABBREV, START_WY, END_WY)
        print(f"  DWR: {len(dwr):,} days, {dwr.index.min().date()} to {dwr.index.max().date()}")
        q, source = combine_sources(usgs, dwr)
    except Exception as err:
        print(f"  Could not get DWR data ({err}). Continuing with USGS only.")
        q, source = usgs, None
    print(f"  Combined: {len(q):,} days, {q.index.min().date()} to {q.index.max().date()}")

    annual = summarize_by_water_year(q, source)
    skipped = (END_WY - START_WY + 1) - len(annual)
    print(f"  {len(annual)} complete water years ({skipped} skipped for missing days)")

    trends = trend_table(annual)
    print("\nMann-Kendall trend tests")
    print(trends.to_string(index=False))

    annual.to_csv("poudre_annual_metrics.csv")
    trends.to_csv("poudre_trend_results.csv", index=False)
    plot(annual, trends, "poudre_streamflow_trends.png")
    print("\nSaved poudre_annual_metrics.csv, poudre_trend_results.csv, "
          "and poudre_streamflow_trends.png")


if __name__ == "__main__":
    main()
