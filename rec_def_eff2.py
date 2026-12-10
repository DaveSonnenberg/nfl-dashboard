"""Receiver efficiency vs opponent pass defense, on the capped model (research).
Adds exp(b * log(opp_ypa_ratio)) to rec_yards (and c * log(...) to receptions). Fit 2024-25, test 2026.
opp_ypa_ratio = the same opponent yards-per-attempt-allowed ratio the QB projection uses."""
import json, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
sys.path.insert(0, ".")
import props_model as pm, odds as od
C = json.loads(open("model/coefs.json").read()); DIST = json.loads(open("model/dist_specs.json").read())
R = pd.read_pickle("/tmp/R_cap.pkl"); h = R["history"]; q = R["qb_history"]
h = h[~h.upcoming & h.pos.isin(["WR", "TE", "RB"]) & (h.E_tgt >= 1)].dropna(subset=["opp_ypa_ratio"]).copy()
h["lx"] = np.log(h.opp_ypa_ratio.clip(0.6, 1.5))
h["m_y"] = np.maximum(pm.apply(h, "rec_yards", C["rec_yards"]), 1e-3); h["m_r"] = np.maximum(pm.apply(h, "receptions", C["receptions"]), 1e-3)
def fit(m0, x, y): return minimize_scalar(lambda b: np.mean(m0 * np.exp(b * x) - y * b * x), bounds=(-3, 3), method="bounded").x
def dev(y, m):
    y = np.asarray(y, float); m = np.maximum(np.asarray(m, float), 1e-3)
    return np.mean(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - (y - m)))
tr, te = h[h.season <= 2025], h[h.season == 2026]
pd.set_option("display.width", 220)
h["dq"] = pd.qcut(h.opp_ypa_ratio, 5, labels=["best pass D", "2", "3", "4", "worst pass D"])
print("Capped model, actual vs projection by opponent pass D:")
print(h.groupby(["dq"], observed=True).apply(lambda x: pd.Series({"rows": len(x), "rec yds %": (x.receiving_yards.sum() / x.m_y.sum() - 1) * 100,
     "receptions %": (x.receptions.sum() / x.m_r.sum() - 1) * 100})).round(1).to_string())
B = {}
for mk, y, m in [("rec_yards", "receiving_yards", "m_y"), ("receptions", "receptions", "m_r")]:
    b = fit(tr[m].to_numpy(), tr.lx.to_numpy(), tr[y].to_numpy(float)); B[mk] = b
    per = {s: round(fit(d[m].to_numpy(), d.lx.to_numpy(), d[y].to_numpy(float)), 2) for s, d in h.groupby("season")}
    m1 = te[m] * np.exp(b * te.lx)
    print(f"\n{mk}: b = {b:.2f} (per season {per}); at Seattle-like 0.87 ratio: {(0.87 ** b - 1) * 100:+.1f}%")
    print(f"  2026 test: dev {dev(te[y], te[m]):.4f} -> {dev(te[y], m1):.4f}; MAE {np.abs(te[y] - te[m]).mean():.3f} -> {np.abs(te[y] - m1).mean():.3f}")
    h[m + "1"] = h[m] * np.exp(b * h.lx)
print("\n2026, after, by pass D (rec yds %):"); print(h[h.season == 2026].groupby("dq", observed=True).apply(lambda x: pd.Series({"before": (x.receiving_yards.sum() / x.m_y.sum() - 1) * 100, "after": (x.receiving_yards.sum() / x.m_y1.sum() - 1) * 100})).round(1).to_string())
# DK
G = pd.read_pickle("/tmp/G_wx.pkl"); G = G[(G.mkt == "Receiving")].copy()
cap = h[["game_id", "player_id", "m_y"]].drop_duplicates(["game_id", "player_id"])
R0 = pd.read_pickle("/tmp/R_now.pkl")["history"]
r0 = R0[["game_id", "player_id"]].assign(m0=np.maximum(pm.apply(R0, "rec_yards", C["rec_yards"]), 1e-3)).drop_duplicates(["game_id", "player_id"])
opp = h[["game_id", "player_id", "lx"]].drop_duplicates(["game_id", "player_id"])
G = G.merge(cap, on=["game_id", "player_id"], how="left").merge(r0, on=["game_id", "player_id"], how="left").merge(opp, on=["game_id", "player_id"], how="left")
G["capr"] = (G.m_y / G.m0).fillna(1.0); G["lx"] = G.lx.fillna(0)
res = []
for v, mu in [("current (no caps)", G.mu), ("caps", G.mu * G.capr), ("caps + defense eff", G.mu * G.capr * np.exp(B["rec_yards"] * G.lx))]:
    p = np.array([float(pm.p_over(DIST.get(dd, DIST["rec_yards"]), mm, l)) for dd, mm, l in zip(G.dist, mu, G.line)])
    e = p - G.book_p.to_numpy(); pick = np.where(e >= 0, "over", "under")
    dec = od.american_to_decimal(np.where(pick == "over", G.over, G.under))
    prof = np.where(G.result == "push", 0, np.where(G.result == pick, dec - 1, -1.0)); win = np.where(G.result == "push", np.nan, (G.result == pick).astype(float))
    for per, m in [("2025 (in fit)", G.season == 2025), ("2026 wk1-9", (G.season == 2026) & (G.wk < 10)), ("2026 wk10-13", (G.season == 2026) & (G.wk >= 10))]:
        m = m.to_numpy()
        for lab, k in [("edge 5%+", np.abs(e) >= .05), ("unders 20%+", -e >= .2), ("overs 5%+", e >= .05), ("vs top-quintile pass D, overs 5%+", (G.lx <= np.log(0.94)).to_numpy() & (e >= .05))]:
            kk = m & k
            res.append(dict(v=v, period=per, bets=lab, n=int(kk.sum()), roi=prof[kk].mean() if kk.sum() else np.nan))
D = pd.DataFrame(res)
print("\nDraftKings receiving yards ROI (n):")
t = D.pivot_table(index=["period", "bets"], columns="v", values="roi", sort=False).round(3); n = D.pivot_table(index=["period", "bets"], columns="v", values="n", sort=False)
print(t.astype(str).add(" (").add(n.astype(int).astype(str)).add(")").to_string())
json.dump(B, open("/tmp/def_eff_b.json", "w"))
