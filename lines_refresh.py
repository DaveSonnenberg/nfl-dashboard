"""'Lines' button in the Props tab: add last week's closing prop lines to the history file and rebuild the trackers.

On click: pulls pre-game lines (all books, 5 markets) for completed games not yet in
history/props_lines_history.csv (stops if Odds API credits would fall below 500,000), appends them,
reruns model/dk_mkt_track.py and model/box_track.py, then commits those three files to GitHub main.
The commit is what makes it stick: Streamlit Cloud storage is wiped on reboot.

Secrets needed: ODDS_API_KEY (already used for odds) and GITHUB_TOKEN (fine-grained token,
this repo only, Contents: read and write). Neither is ever shown.
"""
from __future__ import annotations

import base64
import hashlib
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

import history_pull as hp

ROOT = Path(__file__).resolve().parent
REPO = "DaveSonnenberg/nfl-dashboard"
BRANCH = "main"
HIST = "history/props_lines_history.csv"
TRACKERS = {"model/dk_mkt_track.py": "model/dk_mkt_track.csv", "model/box_track.py": "model/box_track.csv"}
MARKETS = ["player_reception_yds", "player_rush_yds", "player_pass_yds", "player_receptions", "player_rush_attempts"]
FLOOR = 500_000
COLS = ["season", "week", "game_type", "game_id", "kickoff", "snapshot", "home", "away",
        "book", "market", "player_raw", "line", "over", "under"]
AUTHOR = {"name": "Dave Sonnenberg", "email": "DaveSonnenberg@users.noreply.github.com"}


def _secret(name: str) -> str | None:
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def _season() -> int:
    t = date.today()
    return t.year if t.month >= 8 else t.year - 1


def _have() -> set[str]:
    try:
        return set(pd.read_csv(ROOT / HIST, usecols=["game_id"])["game_id"])
    except (OSError, ValueError):
        return set()


@st.cache_data(ttl=3600, show_spinner=False)
def _completed(season: int) -> pd.DataFrame:
    return hp.games([season])


def missing() -> pd.DataFrame:
    G = _completed(_season())
    return G[~G["game_id"].isin(_have())].reset_index(drop=True)


# ---------------- GitHub (REST, git data API: handles the 15 MB history file)
def _gh(method: str, path: str, token: str, **kw):
    r = requests.request(method, f"https://api.github.com/repos/{REPO}/{path}", timeout=120,
                         headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                  "X-GitHub-Api-Version": "2022-11-28"}, **kw)
    if r.status_code >= 400:
        raise RuntimeError(f"GitHub {method} {path.split('?')[0]} -> {r.status_code}: {r.text[:200]}")
    return r.json()


def _blob_sha(b: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def _sync_history(token: str) -> None:
    """Make the local history file match main (the app's copy can be older than main)."""
    entry = next((e for e in _gh("GET", f"contents/history?ref={BRANCH}", token) if e["path"] == HIST), None)
    if entry is None:
        return
    local = (ROOT / HIST).read_bytes() if (ROOT / HIST).exists() else b""
    if _blob_sha(local) != entry["sha"]:
        blob = _gh("GET", f"git/blobs/{entry['sha']}", token)
        (ROOT / HIST).write_bytes(base64.b64decode(blob["content"]))


def _commit(token: str, paths: list[str], message: str) -> str:
    head = _gh("GET", f"git/ref/heads/{BRANCH}", token)["object"]["sha"]
    base_tree = _gh("GET", f"git/commits/{head}", token)["tree"]["sha"]
    tree = []
    for p in paths:
        b = _gh("POST", "git/blobs", token, json={"content": base64.b64encode((ROOT / p).read_bytes()).decode(),
                                                  "encoding": "base64"})
        tree.append({"path": p, "mode": "100644", "type": "blob", "sha": b["sha"]})
    t = _gh("POST", "git/trees", token, json={"base_tree": base_tree, "tree": tree})
    c = _gh("POST", "git/commits", token, json={"message": message, "tree": t["sha"], "parents": [head],
                                                "author": AUTHOR})
    _gh("PATCH", f"git/refs/heads/{BRANCH}", token, json={"sha": c["sha"], "force": False})
    return c["sha"]


# ---------------- the run
def _pull(key: str, G: pd.DataFrame, progress) -> tuple[pd.DataFrame, dict]:
    saved = (hp.MARKETS, hp.CREDIT_FLOOR, hp.RAW, hp.CSV, hp._SAVED)   # admin page shares this module
    tmp = Path(tempfile.mkdtemp(prefix="lines_refresh_"))
    try:
        hp.MARKETS, hp.CREDIT_FLOOR = MARKETS, FLOOR
        hp.RAW, hp.CSV, hp._SAVED = tmp / "raw", tmp / "lines.csv.gz", None
        state = hp.pull(key, G, progress)
        d = hp.combine()
    finally:
        hp.MARKETS, hp.CREDIT_FLOOR, hp.RAW, hp.CSV, hp._SAVED = saved
    return (d[COLS] if len(d) else pd.DataFrame(columns=COLS)), state


def _append(new: pd.DataFrame) -> int:
    """Append rows for games not already in the file, keeping its CRLF line endings."""
    new = new[~new["game_id"].isin(_have())].drop_duplicates()
    if new.empty:
        return 0
    path = ROOT / HIST
    raw = path.read_bytes()
    eol = "\r\n" if b"\r\n" in raw[:4096] else "\n"      # match the file (currently plain \n)
    sep = b"" if raw.endswith(b"\n") else eol.encode()
    path.write_bytes(raw + sep + new.to_csv(index=False, header=False, lineterminator=eol).encode())
    return len(new)


def _run_tracker(script: str) -> str:
    # box tracker: recompute this season only and keep earlier seasons' rows (keeps memory low on Streamlit Cloud)
    args = ["--current"] if script.endswith("box_track.py") else []
    r = subprocess.run([sys.executable, script, *args], cwd=ROOT, capture_output=True, text=True, timeout=900)
    if r.returncode:
        raise RuntimeError(f"{script} failed: {(r.stderr or r.stdout)[-400:]}")
    return r.stdout.strip()


def _n(x) -> str:
    return "?" if x is None else f"{x:,.0f}"


def render(container) -> bool:
    """Popover in the Props control row. Returns True after a successful refresh (caller clears its caches)."""
    key, token = _secret("ODDS_API_KEY"), _secret("GITHUB_TOKEN")
    pop = container.popover("Lines", icon=":material/history:", width="stretch",
                            help="Add last week's closing prop lines to the line history and update the signal records.")
    with pop:
        if not key or not token:
            st.warning("Needs " + " and ".join(n for n, v in (("ODDS_API_KEY", key), ("GITHUB_TOKEN", token)) if not v)
                       + " in the app's Secrets.")
            return False
        try:
            G = missing()
        except Exception as e:
            st.error(f"Could not load the schedule: {e}")
            return False
        if G.empty:
            st.caption("Line history is up to date: every completed game this season is in it.")
            if st.session_state.get("lr_result"):
                st.success(st.session_state["lr_result"])
            return False
        est = len(G) * 10 * len(MARKETS) + G["snap"].nunique()
        st.write(f"**{len(G)}** completed games not in the history "
                 f"(weeks {', '.join(str(w) for w in sorted(G['week'].unique()))}) · about **{est:,} credits**.")
        if not st.button("Pull and save", type="primary", key="lr_go"):
            return False
        bar, line = st.progress(0.0), st.empty()

        def prog(k, n, gid, s):
            bar.progress(min(k / max(n, 1), 1.0))
            line.caption(f"{k}/{n} · {gid} · credits used {_n(s['used'])} · remaining {_n(s['remaining'])}")

        try:
            with st.spinner("Syncing history from GitHub…"):
                _sync_history(token)
            G = missing()
            new, state = _pull(key, G, prog)
            if state["stop_reason"]:
                st.warning(f"Pull stopped early: {state['stop_reason']}")
            rows = _append(new)
            if not rows:
                st.warning("No lines came back, so nothing was saved." +
                           (f" No Odds API event for: {', '.join(state['unmatched'])}" if state["unmatched"] else ""))
                return False
            out = []
            for script in TRACKERS:
                with st.spinner(f"Running {script}…"):
                    out.append(_run_tracker(script))
            games = new["game_id"].nunique()
            with st.spinner("Saving to GitHub…"):
                sha = _commit(token, [HIST, *TRACKERS.values()],
                              f"Prop lines: add {games} games ({rows:,} rows); rebuild DK-vs-market and box trackers")
        except Exception as e:
            st.error(f"Refresh failed: {e}")
            if (ROOT / HIST).exists():
                st.download_button("Download the history file as it stands", (ROOT / HIST).read_bytes(),
                                   file_name="props_lines_history.csv", mime="text/csv")
            return False
        msg = (f"Added {games} games ({rows:,} rows) · credits used {_n(state['used'])}, remaining "
               f"{_n(state['remaining'])} · saved to GitHub ({sha[:7]}).")
        st.session_state["lr_result"] = msg
        st.success(msg)
        st.code("\n\n".join(out), language=None)
        _completed.clear()
        return True
