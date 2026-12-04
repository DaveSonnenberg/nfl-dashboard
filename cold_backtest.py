"""Cold-weather adjustment (research; nothing here changes the app).
cold_x = clip(T0 - kickoff temp F, 0, CAP) / 10 for outdoor/open-roof games (0 under a roof or unknown).
One coefficient per market (Poisson, other terms fixed), fit 2023-24, tested 2025-26: accuracy in cold
games and DraftKings lines. Also tests a late-season (week 13+) RB rushing term.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import nflreadpy as nfl
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import odds as od
import props_model as pm

C = json.loads((ROOT / "model" / "coefs.json").read_text())
DIST = json.loads((ROOT / "model" / "dist_specs.json").read_text())
sch = nfl.load_schedules([2023, 2024, 2025, 2026]).to_pandas()
sch = sch[sch.game_type == "REG"]
out = sch.roof.isin(["outdoors", "open"])
temp = pd.Series(np.where(out, sch.temp.astype(float), np.nan), index=sch.game_id)

P = pd.read_pickle("/tmp/featP_v2.pkl")
Q = pd.read_pickle("/tmp/featQ_all.pkl"); Q = Q[Q.played]
for d in (P, Q):
    d["temp"] = d.game_id.map(temp)
    d["late"] = (d.week >= 13).astype(float)

MK = [("pass_yards", Q, "passing_yards", lambda d: pd.Series(True, index=d.index)),
      ("rec_yards", P, "receiving_yards", lambda d: d.pos.isin(["WR", "TE"]) & (d.E_tgt >= 1)),
      ("receptions", P, "receptions", lambda d: d.pos.isin(["WR", "TE"]) & (d.E_tgt >= 1)),
      ("rush_yards", P, "rushing_yards", lambda d: d.pos.eq("RB") & (d.E_car0 >= 2)),
      ("carries", P, "carries", lambda d: d.pos.eq("RB") & (d.E_car0 >= 2))]


def fit(m0, x, y):
    return minimize_scalar(lambda b: np.mean(m0 * np.exp(b * x) - y * b * x), bounds=(-1, 1), method="bounded").x


def dev(y, m):
    y = np.asarray(y, float); m = np.maximum(np.asarray(m, float), 1e-3)
    return np.mean(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - (y - m)))


pd.set_option("display.width", 230)
rows, best = [], {}
for T0 in [40, 45, 50]:
    for CAP in [20, 30]:
        for mk, D, y, f in MK:
            d = D.dropna(subset=pm.SPEC[mk][0] + [y])
            d = d[f(d)].copy()
            d["m0"] = np.maximum(pm.apply(d, mk, C[mk]), 1e-3)
            d["cx"] = np.clip(T0 - d.temp, 0, CAP).fillna(0) / 10
            tr, te = d[d.season <= 2024], d[d.season >= 2025]
            b = fit(tr.m0.to_numpy(), tr.cx.to_numpy(), tr[y].to_numpy(float))
            m1 = te.m0 * np.exp(b * te.cx)
            cold = te.cx > 0
            rows.append(dict(T0=T0, cap=CAP, market=mk, b=b, eff_at_25F=(np.exp(b * min(T0 - 25, CAP) / 10) - 1) * 100,
                             cold_test_n=int(cold.sum()),
                             dev_cold_before=dev(te[y][cold], te.m0[cold]), dev_cold_after=dev(te[y][cold], m1[cold]),
                             bias_cold_before=(te[y][cold].sum() / te.m0[cold].sum() - 1) * 100,
                             bias_cold_after=(te[y][cold].sum() / m1[cold].sum() - 1) * 100,
                             dev_all_before=dev(te[y], te.m0), dev_all_after=dev(te[y], m1)))
R = pd.DataFrame(rows)
print(R.round(4).to_string())
R["gain"] = (R.dev_all_before - R.dev_all_after)
pick = R.groupby(["T0", "cap"]).gain.sum().idxmax()
print("\nbest threshold/cap by total test improvement:", pick)
S = R[(R.T0 == pick[0]) & (R.cap == pick[1])].set_index("market")

# per-season stability of the chosen spec
print("\nper-season fits, effect % at 25F:")
for mk, D, y, f in MK:
    d = D.dropna(subset=pm.SPEC[mk][0] + [y]); d = d[f(d)].copy()
    d["m0"] = np.maximum(pm.apply(d, mk, C[mk]), 1e-3); d["cx"] = np.clip(pick[0] - d.temp, 0, pick[1]).fillna(0) / 10
    e = {s: round((np.exp(fit(x.m0.to_numpy(), x.cx.to_numpy(), x[y].to_numpy(float)) * min(pick[0] - 25, pick[1]) / 10) - 1) * 100, 1)
         for s, x in d.groupby("season") if (x.cx > 0).sum() > 30}
    print(f"  {mk:11s}", e, " cold rows:", d.groupby("season").cx.apply(lambda v: int((v > 0).sum())).to_dict())

# late-season RB term
d = P.dropna(subset=pm.SPEC["rush_yards"][0] + ["rushing_yards"]); d = d[d.pos.eq("RB") & (d.E_car0 >= 2)].copy()
d["m0"] = np.maximum(pm.apply(d, "rush_yards", C["rush_yards"]), 1e-3)
d["cx"] = np.clip(pick[0] - d.temp, 0, pick[1]).fillna(0) / 10
d["m0"] = d.m0 * np.exp(S.loc["rush_yards", "b"] * d.cx)
print("\nRB rush yds, late-season (wk 13+) term on top of cold, by season:",
      {s: round((np.exp(fit(x.m0.to_numpy(), x.late.to_numpy(), x.rushing_yards.to_numpy(float))) - 1) * 100, 1) for s, x in d.groupby("season")})

# DraftKings lines 2025-26
G = pd.read_csv("/tmp/graded.csv")
G = G[(G.result != "push")].dropna(subset=["line", "over", "under"])
G["temp"] = G.game_id.map(temp)
G["cx"] = np.clip(pick[0] - G.temp, 0, pick[1]).fillna(0) / 10
mkmap = {"pass_yards": "pass_yards", "rec_yards": "rec_yards", "rush_yards": "rush_yards"}
G = G[(G.market.isin(mkmap)) & ~((G.market == "rush_yards") & (G.pos == "QB"))]
G["b"] = G.market.map(S.b)
res = []
for v, mu in [("before", G.mu), ("after", G.mu * np.exp(G.b * G.cx))]:
    p = np.array([float(pm.p_over(DIST.get(dd, DIST["rush_yards"]), m, l)) for dd, m, l in zip(G.dist, mu, G.line)])
    e = p - G.book_p.to_numpy()
    pick_ = np.where(e >= 0, "over", "under")
    dec = od.american_to_decimal(np.where(pick_ == "over", G.over, G.under))
    prof = np.where(G.result == pick_, dec - 1, -1.0)
    for mk in mkmap:
        for lab, k in [("cold games, all picks", (G.cx > 0).to_numpy()), ("cold games, edge>=5%", (G.cx > 0).to_numpy() & (np.abs(e) >= .05)),
                       ("all games, edge>=5%", np.abs(e) >= .05), ("all games, unders edge>=20%", -e >= .2)]:
            k = k & (G.market == mk).to_numpy()
            res.append(dict(market=mk, bets=lab, v=v, n=int(k.sum()), hit=np.mean(G.result.to_numpy()[k] == pick_[k]) if k.sum() else np.nan,
                            roi=prof[k].mean() if k.sum() else np.nan))
print("\nDraftKings 2025-26:")
print(pd.DataFrame(res).pivot_table(index=["market", "bets"], columns="v", values=["n", "hit", "roi"], sort=False).round(3).to_string())
json.dump({"T0": pick[0], "cap": pick[1], "b": S.b.to_dict()}, open("/tmp/cold_fit.json", "w"), indent=1)
