"""Track record lookup for the Props table: how picks like this one have done against DraftKings.
Group = market x position x side (over/under) x edge bucket (5-10, 10-15, 15-20, 20%+), from the graded
lines (run model/grade_lines.py first; out of sample, coefs refit per test season). Writes model/track_record.json.
    python model/track_record.py /tmp/graded.csv"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BINS = [0.05, 0.10, 0.15, 0.20, 1.01]
LABELS = ["5-10", "10-15", "15-20", "20+"]

if __name__ == "__main__":
    G = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "/tmp/graded.csv")
    G = G.dropna(subset=["line", "model_p", "actual"])
    G = G[G["result"] != "push"]
    G["b"] = pd.cut(G["edge"], BINS, labels=LABELS, right=False)
    G = G.dropna(subset=["b"])
    out = {}
    for (mk, pos, side, b), d in G.groupby(["market", "pos", "pick", "b"], observed=True):
        out[f"{mk}|{pos}|{side}|{b}"] = {"n": int(len(d)), "hit": round(float(d["win"].mean()), 4),
                                         "roi": round(float(d["profit"].mean()), 4)}
    seasons = sorted(G["season"].unique().tolist())
    meta = {"source": f"DraftKings lines, seasons {seasons}, through {G['game_id'].max()}", "groups": len(out)}
    p = Path(__file__).with_name("track_record.json")
    p.write_text(json.dumps({"meta": meta, "groups": out}, indent=1))
    print(f"wrote {p} ({len(out)} groups); {meta['source']}")
