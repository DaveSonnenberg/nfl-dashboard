"""Lines button (Props tab): pull closing prop lines for completed games missing from the history, append them
to history/props_lines_history.csv, rebuild the two signal trackers, and save all three files to GitHub (main).

Needs two Streamlit secrets: ODDS_API_KEY (already used by the Odds button) and GITHUB_TOKEN (a fine-grained token
limited to the nfl-dashboard repo with Contents: Read and write). Without the token the pull still works for the
running app, but the new rows are lost when the app restarts.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import tempfile
from pathlib import Path

import pandas as pd
import requests

import history_pull as hp
import odds as od

ROOT = Path(__file__).resolve().parent
HIST = ROOT / "history" / "props_lines_history.csv"
FILES = ["history/props_lines_history.csv", "model/dk_mkt_track.csv", "model/box_track.csv"]
REPO = "DaveSonnenberg/nfl-dashboard"
BRANCH = "main"
CREDIT_FLOOR = 500_000
COLS = ["season", "week", "game_type", "game_id", "kickoff", "snapshot", "home", "away",
        "book", "market", "player_raw", "line", "over", "under"]


def have_ids() -> set[str]:
    try:
        return set(pd.read_csv(HIST, usecols=["game_id"])["game_id"])
    except (OSError, ValueError):
        return set()


def missing(season: int) -> pd.DataFrame:
    """Completed games this season (incl. playoffs) with no lines in the history yet."""
    G = hp.games([season])
    return G[~G["game_id"].isin(have_ids())].reset_index(drop=True)


def estimate(G: pd.DataFrame) -> int:
    return len(G) * 10 * len(hp.MARKETS) + G["snap"].nunique()


def _rows(raw: Path) -> pd.DataFrame:
    frames = []
    for f in sorted(raw.glob("*/*.json")):
        j = json.loads(f.read_text())
        w = od.parse({"events": [j["event"]]}) if j["event"] else pd.DataFrame()
        if len(w):
            frames.append(w.assign(season=j["season"], week=j["week"], game_type=j["game_type"],
                                   game_id=j["game_id"], kickoff=j["kickoff"], snapshot=j["snapshot"]))
    return pd.concat(frames, ignore_index=True)[COLS] if frames else pd.DataFrame(columns=COLS)


def append(new: pd.DataFrame) -> int:
    """Append rows for games not already in the history file. Returns rows added."""
    new = new[~new["game_id"].isin(have_ids())]
    if new.empty:
        return 0
    new = new.sort_values(["kickoff", "game_id", "market", "player_raw", "book"])
    with open(HIST, "a", newline="") as fh:
        new.to_csv(fh, header=not HIST.exists() or HIST.stat().st_size == 0, index=False, lineterminator="\n")
    return len(new)


def _run(script: str, **kw):
    spec = importlib.util.spec_from_file_location(Path(script).stem, ROOT / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main(**kw)


def trackers() -> dict:
    """Rebuild model/dk_mkt_track.csv (all seasons) and model/box_track.csv (current season only).
    Returns this season's records: {name: (bets, hit rate, ROI)}."""
    T = _run("model/dk_mkt_track.py")
    B = _run("model/box_track.py", current_only=True)
    cur = int(T["season"].max())
    d = T[T["market"].isin(["rec_yards", "rush_yards"]) & (T["side"] == "under") & T["roi_lean"].notna()
          & (T["season"] == cur)]
    b = B[(B["signal"] == "heavy_box_rb_under") & B["roi"].notna() & (B["season"] == cur)]
    rec = lambda x, roi: (len(x), float((x.loc[x["result"] != "push", "result"] == "under").mean()), float(x[roi].mean()))
    return {"season": cur, "DK +N vs mkt (rec/rush yds unders)": rec(d, "roi_lean"),
            "Heavy box D (RB rush yds unders)": rec(b, "roi")}


def github_save(token: str, message: str) -> str:
    """Commit FILES (current local contents) to REPO/BRANCH in one commit. Returns the commit sha."""
    api = f"https://api.github.com/repos/{REPO}"
    h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
         "X-GitHub-Api-Version": "2022-11-28"}

    def call(method, url, **kw):
        r = requests.request(method, f"{api}{url}", headers=h, timeout=120, **kw)
        if r.status_code >= 400:
            raise RuntimeError(f"GitHub {method} {url}: {r.status_code} {r.text[:200]}")
        return r.json()

    head = call("GET", f"/git/ref/heads/{BRANCH}")["object"]["sha"]
    base = call("GET", f"/git/commits/{head}")["tree"]["sha"]
    tree = []
    for f in FILES:
        blob = call("POST", "/git/blobs", json={"content": base64.b64encode((ROOT / f).read_bytes()).decode(),
                                                "encoding": "base64"})["sha"]
        tree.append({"path": f, "mode": "100644", "type": "blob", "sha": blob})
    new_tree = call("POST", "/git/trees", json={"base_tree": base, "tree": tree})["sha"]
    commit = call("POST", "/git/commits", json={
        "message": message, "tree": new_tree, "parents": [head],
        "author": {"name": "Dave Sonnenberg", "email": "DaveSonnenberg@users.noreply.github.com"}})["sha"]
    call("PATCH", f"/git/refs/heads/{BRANCH}", json={"sha": commit})
    return commit


def refresh(key: str, token: str | None, season: int, progress=lambda *a: None) -> dict:
    """The whole button: pull missing games, append, rebuild trackers, save to GitHub."""
    G = missing(season)
    res = {"games": len(G), "rows": 0, "used": 0.0, "remaining": None, "stop": None, "empty": 0,
           "unmatched": [], "saved_to_github": None, "records": {}}
    if G.empty:
        return res
    hp.CREDIT_FLOOR = CREDIT_FLOOR
    with tempfile.TemporaryDirectory() as tmp:
        hp.RAW = Path(tmp)
        hp._SAVED = have_ids()
        st = hp.pull(key, G, progress)
        res.update(used=st["used"], remaining=st["remaining"], stop=st["stop_reason"], empty=st["empty"],
                   unmatched=st["unmatched"])
        res["rows"] = append(_rows(Path(tmp)))
    if res["rows"] == 0:
        return res
    res["records"] = trackers()
    if token:
        wk = sorted(G["week"].unique())
        res["saved_to_github"] = github_save(
            token, f"Lines refresh: {season} week {', '.join(map(str, wk))} "
                   f"({len(G)} games, {res['rows']:,} rows) + trackers")
    return res
