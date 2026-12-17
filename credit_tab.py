"""Credit spreads tab: tier spreads, inter-tier gaps, and a "stress ladder".

Data: ICE BofA option-adjusted spreads from FRED (public CSV endpoint, no API key).
Note: since April 2026 FRED only carries ~3 years of history for ICE series, so
percentiles here are "vs the last ~3 years", not vs full history.
"""

from io import StringIO

import altair as alt
import pandas as pd
import requests
import streamlit as st

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

# Tier spreads, safest -> riskiest
TIERS = {
    "AAA": "BAMLC0A1CAAA",
    "BBB": "BAMLC0A4CBBB",
    "BB": "BAMLH0A1HYBB",
    "B": "BAMLH0A2HYB",
    "CCC": "BAMLH0A3HYC",
}
AGG = {"IG": "BAMLC0A0CM", "HY": "BAMLH0A0HYM2"}

# Gaps: name -> (riskier, safer, reference line in % or None, reference label)
GAPS = {
    "BBB − AAA": ("BBB", "AAA", 2.0, "200bp (video threshold)"),
    "HY − IG": ("HY", "IG", None, None),
    "B − BB": ("B", "BB", None, None),
    "CCC − B": ("CCC", "B", 7.8, "7.8% (video threshold)"),
    "CCC − BB": ("CCC", "BB", None, None),
}
GAP_HELP = {
    "BBB − AAA": "Weakest vs strongest investment grade. Widens when fallen-angel (downgrade-to-junk) risk rises.",
    "HY − IG": "Junk vs investment grade overall. The broadest risk-appetite gauge.",
    "B − BB": "Middle of junk vs top of junk. Widening here = stress moving up from the bottom.",
    "CCC − B": "Bottom rung vs middle of junk. Widens first when lenders pull back from the weakest borrowers.",
    "CCC − BB": "Full width of the junk ladder (decompression).",
}
LADDER = ["CCC", "B", "BB", "BBB", "AAA"]  # order stress usually travels
WIN = 21  # trading days ≈ 1 month


@st.cache_data(ttl=6 * 3600, show_spinner="Pulling spreads from FRED…")
def load_spreads() -> pd.DataFrame:
    frames = []
    for name, sid in {**TIERS, **AGG}.items():
        r = requests.get(FRED_CSV.format(sid), timeout=30,
                         headers={"User-Agent": "Mozilla/5.0 (credit-dashboard)"})
        r.raise_for_status()
        s = pd.read_csv(StringIO(r.text), na_values=".")
        s.columns = ["date", name]
        s["date"] = pd.to_datetime(s["date"])
        frames.append(s.set_index("date"))
    df = pd.concat(frames, axis=1).sort_index()
    # Month-end weekend rows (accrued-interest quirk) and holidays: keep rows with most tiers present
    df = df.dropna(thresh=len(df.columns) - 1).ffill()
    for g, (hi, lo, *_) in GAPS.items():
        df[g] = df[hi] - df[lo]
    return df


def _chg(s: pd.Series, n: int) -> float:
    return s.iloc[-1] - s.iloc[-1 - n] if len(s) > n else float("nan")


def _pctile(s: pd.Series) -> float:
    return (s.dropna() <= s.iloc[-1]).mean()


def _z_1m(s: pd.Series) -> float:
    """How unusual the last month's move is vs all 1-month moves in the window."""
    d = s.diff(WIN).dropna()
    return (d.iloc[-1] - d.mean()) / d.std() if len(d) > 30 and d.std() > 0 else float("nan")


def bp(x: float, signed: bool = False) -> str:
    if pd.isna(x):
        return "–"
    return f"{x * 100:+.0f} bp" if signed else f"{x * 100:.0f} bp"


def ladder_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in LADDER + ["HY", "IG"]:
        s = df[t]
        rows.append({
            "Tier": t,
            "Spread": s.iloc[-1] * 100,
            "1w": _chg(s, 5) * 100,
            "1m": _chg(s, WIN) * 100,
            "3m": _chg(s, 63) * 100,
            "1m move z": _z_1m(s),
            "Pctile (3y)": _pctile(s),
        })
    return pd.DataFrame(rows)


def stress_stage(lt: pd.DataFrame) -> tuple[int, str]:
    """Heuristic: a tier counts as 'widening' if its 1-month move is > 1 std above normal."""
    w = set(lt.loc[lt["1m move z"] > 1, "Tier"])
    if "BBB" in w or "AAA" in w:
        return 4, "Investment grade widening: stress has reached the top of the ladder."
    if "BB" in w:
        return 3, "BB widening: stress has spread across junk."
    if "B" in w:
        return 2, "CCC/B widening: stress moving up from the bottom rung."
    if "CCC" in w:
        return 1, "Only CCC widening: stress confined to the weakest borrowers."
    return 0, "No tier moving unusually fast in the last month."


def render():
    st.caption("ICE BofA option-adjusted spreads via FRED, refreshed every 6 hours. "
               "FRED keeps ~3 years of these series, so percentiles are vs the last ~3 years. "
               "Not investment advice.")
    try:
        df = load_spreads()
    except Exception as e:  # network / FRED outage
        st.error(f"Couldn't load FRED data: {e}")
        return
    asof = df.index[-1].date()

    # ---- Stress ladder --------------------------------------------------
    lt = ladder_table(df)
    stage, msg = stress_stage(lt)
    st.subheader(f"Stress ladder · stage {stage}/4 · as of {asof}")
    (st.warning if stage >= 2 else st.info)(msg)
    st.dataframe(
        lt.style.format({"Spread": "{:.0f}", "1w": "{:+.0f}", "1m": "{:+.0f}", "3m": "{:+.0f}",
                         "1m move z": "{:+.1f}", "Pctile (3y)": "{:.0%}"})
          .background_gradient(cmap="RdYlGn_r", subset=["1m move z"], vmin=-2.5, vmax=2.5)
          .background_gradient(cmap="RdYlGn_r", subset=["Pctile (3y)"], vmin=0, vmax=1),
        hide_index=True, width="stretch",
        column_config={
            "Spread": st.column_config.NumberColumn(help="Option-adjusted spread over Treasuries, bp"),
            "1w": st.column_config.NumberColumn(help="Change over 5 trading days, bp"),
            "1m": st.column_config.NumberColumn(help="Change over 21 trading days, bp"),
            "3m": st.column_config.NumberColumn(help="Change over 63 trading days, bp"),
            "1m move z": st.column_config.NumberColumn(
                help="How unusual the last month's move is vs every 1-month move in the window. "
                     "Above +1 counts as 'widening' for the stage."),
            "Pctile (3y)": st.column_config.NumberColumn(
                help="Share of days in the window with a spread at or below today's."),
        })
    st.caption("Stage = highest rung (CCC → B → BB → BBB/AAA) whose 1-month move is > 1 std above normal. "
               "This is a home-made heuristic for spotting stress travelling up the ladder, not a tested signal.")

    # ---- Gap tiles -------------------------------------------------------
    st.subheader("Inter-tier gaps")
    cols = st.columns(len(GAPS))
    for c, (g, (_, _, ref, _)) in zip(cols, GAPS.items()):
        s = df[g]
        c.metric(g, bp(s.iloc[-1]), bp(_chg(s, WIN), signed=True) + " 1m", delta_color="inverse",
                 help=GAP_HELP[g] + f" 3-yr percentile: {_pctile(s):.0%}."
                      + (f" Reference line: {ref * 100:.0f}bp." if ref else ""))

    # ---- Charts ----------------------------------------------------------
    f1, f2, _ = st.columns([2, 3, 4], vertical_alignment="bottom")
    lookback = f1.segmented_control("Lookback", ["3M", "6M", "1Y", "All"], default="1Y", key="cr_lb")
    picked = f2.multiselect("Gaps", list(GAPS), default=["CCC − B", "B − BB", "BBB − AAA"], key="cr_gaps")
    days = {"3M": 92, "6M": 183, "1Y": 365, "All": 10_000}[lookback or "1Y"]
    view = df[df.index >= df.index[-1] - pd.Timedelta(days=days)]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Gap charts** (bp)")
        for g in picked:
            d = view[[g]].reset_index().rename(columns={g: "v"})
            d["v"] *= 100
            line = alt.Chart(d).mark_line().encode(
                x=alt.X("date:T", title=None), y=alt.Y("v:Q", title="bp", scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("date:T"), alt.Tooltip("v:Q", format=".0f", title=g)])
            layers = [line]
            ref, lbl = GAPS[g][2], GAPS[g][3]
            if ref is not None:
                r = pd.DataFrame({"y": [ref * 100], "label": [lbl]})
                layers.append(alt.Chart(r).mark_rule(strokeDash=[4, 4], color="gray")
                              .encode(y="y:Q", tooltip="label:N"))
            st.altair_chart(alt.layer(*layers).properties(title=g, height=180), width="stretch")
    with c2:
        st.markdown("**Change since start of lookback, by tier** (bp)")
        t = view[LADDER] - view[LADDER].iloc[0]
        t = (t * 100).reset_index().melt("date", var_name="Tier", value_name="bp")
        st.altair_chart(
            alt.Chart(t).mark_line().encode(
                x=alt.X("date:T", title=None), y=alt.Y("bp:Q", title="bp change"),
                color=alt.Color("Tier:N", sort=LADDER),
                tooltip=["date:T", "Tier:N", alt.Tooltip("bp:Q", format="+.0f")]
            ).properties(height=420), width="stretch")
        st.caption("Decompression shows as the lines fanning out, CCC first. "
                   "Stress spreading shows as B, then BB, then BBB lifting off the floor.")

    with st.expander("How to read this"):
        st.markdown(
            "- **Spread** = extra yield over Treasuries. Wider = more fear or tighter credit.\n"
            "- **Compression** = tiers converging (risk-on, reaching for yield). "
            "**Decompression** = tiers pulling apart, usually CCC first.\n"
            "- The worrying pattern is stress *climbing* the ladder: CCC → B → BB → BBB. "
            "CCC alone is often a handful of distressed names.\n"
            "- Fixed thresholds (200bp BBB−AAA, 7.8% CCC−B) are shown for reference only. "
            "200bp BBB−AAA has historically been reached mid-crisis (2008, 2020), so treat it as confirmation, "
            "not an early warning. Direction and speed matter more than levels.\n"
            "- Credit spreads lead equities by months at most, and give false alarms (e.g. 2015–16 energy).")
