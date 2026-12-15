"""Game weather for the projection model: wind, rain and cold, outdoor games only.

Played games: nflverse schedule wind (mph at kickoff) when the roof was outdoors/open; rain from the
play-by-play weather text (used for fitting only).
Upcoming games: Open-Meteo hourly forecast (free, no key) at the stadium over the game window.
Domes, closed roofs and retractable roofs (status unknown before the game) count as no wind and no rain.
Model inputs: wind_x = clip(wind - 10 mph, 0, 8); rain_x = chance of rain during the game (0-1;
1 = it rained, for played games); cold_x = clip(50F - kickoff temp, 0, 30) / 10 (model/cold_backtest.py:
fit 2023-24, better on 2025-26 in every market). Unknown -> 0 (neutral).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import requests

CALM = 10.0  # mph; wind below this has no measurable effect
CAP = 8.0    # effect stops growing past CALM + CAP mph (keeps a rare 25-mph game from dominating the fit)
COLD_T0 = 50.0   # F; below this, passing falls and rushing rises
COLD_CAP = 30.0  # effect stops growing below COLD_T0 - COLD_CAP (20F)

# stadium_id -> (lat, lon, kind)   kind: outdoor | dome | retract
STADIUMS = {
    "ATL97": (33.755, -84.401, "retract"), "BAL00": (39.278, -76.623, "outdoor"), "BOS00": (42.091, -71.264, "outdoor"),
    "BUF00": (42.774, -78.787, "outdoor"), "CAR00": (35.226, -80.853, "outdoor"), "CHI98": (41.862, -87.617, "outdoor"),
    "CIN00": (39.095, -84.516, "outdoor"), "CLE00": (41.506, -81.700, "outdoor"), "DAL00": (32.748, -97.093, "retract"),
    "DEN00": (39.744, -105.020, "outdoor"), "DET00": (42.340, -83.046, "dome"), "GNB00": (44.501, -88.062, "outdoor"),
    "HOU00": (29.685, -95.411, "retract"), "IND00": (39.760, -86.164, "retract"), "JAX00": (30.324, -81.637, "outdoor"),
    "KAN00": (39.049, -94.484, "outdoor"), "LAX01": (33.953, -118.339, "dome"), "MIA00": (25.958, -80.239, "outdoor"),
    "MIN01": (44.974, -93.258, "dome"), "NAS00": (36.166, -86.771, "outdoor"), "NOR00": (29.951, -90.081, "dome"),
    "NYC01": (40.814, -74.074, "outdoor"), "PHI00": (39.901, -75.168, "outdoor"), "PHO00": (33.528, -112.263, "retract"),
    "PIT00": (40.447, -80.016, "outdoor"), "SEA00": (47.595, -122.332, "outdoor"), "SFO01": (37.403, -121.970, "outdoor"),
    "TAM00": (27.976, -82.503, "outdoor"), "VEG00": (36.091, -115.184, "dome"), "WAS00": (38.908, -76.865, "outdoor"),
    # international / neutral sites
    "LON00": (51.556, -0.280, "outdoor"), "LON02": (51.604, -0.066, "outdoor"), "FRA00": (50.069, 8.645, "outdoor"),
    "GER00": (48.219, 11.625, "outdoor"), "MUN01": (48.219, 11.625, "outdoor"), "MEX00": (19.303, -99.150, "outdoor"),
    "SAO00": (-23.545, -46.474, "outdoor"), "RIO00": (-22.912, -43.230, "outdoor"), "MAD01": (40.453, -3.688, "retract"),
    "PAR00": (48.924, 2.360, "outdoor"), "MEL00": (-37.820, 144.983, "outdoor"),
}


def fill_from_text(sch: pd.DataFrame, pbp_weather: pd.DataFrame) -> pd.DataFrame:
    """Fill missing schedule temp/wind from the play-by-play weather text ("Temp: 33° F ... Wind: NE 19 mph").
    nflverse's 2026 schedules leave most temps/winds blank; the play-by-play text has them.
    pbp_weather columns: game_id, weather. Returns a copy of sch."""
    w = pbp_weather.drop_duplicates("game_id").set_index("game_id")["weather"].fillna("")
    txt = sch["game_id"].map(w).fillna("")
    t = txt.str.extract(r"Temp:\s*(-?\d+)")[0].astype(float)
    v = txt.str.extract(r"Wind:\s*[A-Za-z]*\s*(\d+)\s*mph")[0].astype(float)
    out = sch.copy()
    out["temp"] = out["temp"].astype(float).fillna(t) if "temp" in out else t
    out["wind"] = out["wind"].astype(float).fillna(v) if "wind" in out else v
    return out


def played_temp(sch: pd.DataFrame) -> pd.Series:
    """Kickoff temperature (F) per game_id for played outdoor/open-roof games; NaN under a roof or unknown."""
    roof = sch["roof"].fillna("")
    t = np.where(roof.isin(["outdoors", "open"]), sch["temp"].astype(float), np.nan)
    return pd.Series(t, index=sch["game_id"].to_numpy())


def cold_x(temp) -> np.ndarray:
    t = np.asarray(temp, float)
    return np.where(np.isfinite(t), np.clip(COLD_T0 - t, 0.0, COLD_CAP) / 10.0, 0.0)


def played_wind(sch: pd.DataFrame) -> pd.Series:
    """Wind (mph) per game_id for played games: 0 under a roof, NaN when unknown."""
    roof = sch["roof"].fillna("")
    w = np.where(roof.isin(["dome", "closed"]), 0.0,
                 np.where(roof.isin(["outdoors", "open"]), sch["wind"].astype(float), np.nan))
    return pd.Series(w, index=sch["game_id"].to_numpy())


PRECIP = re.compile(r"rain|shower|drizzle|snow|sleet|flurr|storm", re.I)


PRECIP_PHRASE = re.compile(r"(?:(light|heavy|steady|scattered)\s+)?(rain|showers?|drizzle|snow|sleet|flurries|"
                           r"thunderstorms?|storms?)", re.I)


def precip_from_text(txt: pd.Series) -> pd.Series:
    """'Light Rain', 'Snow', 'Drizzle'... from the play-by-play weather text (kickoff conditions); '' if none."""
    def one(t):
        m = PRECIP_PHRASE.search(str(t).split("Temp:")[0])
        return " ".join(x for x in m.groups() if x).title() if m else ""
    return txt.fillna("").map(one)


def played_rain(pbp_weather: pd.DataFrame) -> pd.Series:
    """1/0 per game_id from the play-by-play weather text; 0 under a roof. Columns: game_id, weather, roof."""
    w = pbp_weather.drop_duplicates("game_id")
    out = w["roof"].isin(["outdoors", "open"])
    return pd.Series(np.where(out & w["weather"].fillna("").str.contains(PRECIP), 1.0, 0.0), index=w["game_id"].to_numpy())


def forecast(sch: pd.DataFrame, timeout=10) -> dict:
    """{game_id: {"wind": mph, "rain": chance 0-1, "temp": F}} for upcoming games within 15 days.
    Non-outdoor stadiums get 0/0 without a call. One Open-Meteo call per outdoor stadium; failures are
    skipped (that game stays neutral)."""
    up = sch[sch["result"].isna()].copy()
    if up.empty:
        return {}
    kick = pd.to_datetime(up["gameday"] + " " + up["gametime"].fillna("13:00")).dt.tz_localize("America/New_York")
    up["kick_utc"] = kick.dt.tz_convert("UTC")
    up = up[(up["kick_utc"] - pd.Timestamp.now(tz="UTC")) < pd.Timedelta(days=15)]
    out = {}
    for sid, g in up.groupby("stadium_id"):
        lat, lon, kind = STADIUMS.get(sid, (None, None, "retract"))
        if kind != "outdoor":
            out.update({gid: {"wind": 0.0, "rain": 0.0, "temp": np.nan} for gid in g["game_id"]})
            continue
        try:
            r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=timeout, params={
                "latitude": lat, "longitude": lon, "hourly": "wind_speed_10m,precipitation_probability,temperature_2m",
                "wind_speed_unit": "mph", "temperature_unit": "fahrenheit", "timezone": "UTC", "forecast_days": 16})
            r.raise_for_status()
            h = r.json()["hourly"]
            idx = pd.to_datetime(h["time"]).tz_localize("UTC")
            ws = pd.Series(h["wind_speed_10m"], index=idx, dtype=float)
            pp = pd.Series(h.get("precipitation_probability") or [np.nan] * len(idx), index=idx, dtype=float)
            tt = pd.Series(h.get("temperature_2m") or [np.nan] * len(idx), index=idx, dtype=float)
        except Exception:
            continue
        for gid, t in zip(g["game_id"], g["kick_utc"]):
            m = (idx >= t.floor("h")) & (idx <= t + pd.Timedelta(hours=3))  # game window
            if m.any():
                rain = pp[m].max()
                out[gid] = {"wind": float(ws[m].mean()), "rain": float(rain) / 100 if rain == rain else 0.0,
                            "temp": float(tt[m].mean())}
    return out


def wind_x(wind) -> np.ndarray:
    w = np.asarray(wind, float)
    return np.where(np.isfinite(w), np.clip(w - CALM, 0.0, CAP), 0.0)
