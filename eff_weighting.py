"""Efficiency weighting (research). Re-estimates catch rate, yards/target (WR/TE/RB), YPC (RB) and QB YPA with:
  G   last season worth G games (instead of half a season, always)        - "cur" = current rule
  H   in-season half-life in games (inf = all games equal)
  ctx prior pulled toward the player's context instead of the position/league average:
      receivers: aDOT line (league fit) x team's passing efficiency this season; RBs: team YPC this season
  chg last season's weight halved when the player changed teams or his team's starting QB changed
Train 2025 (2024 has no prior season in this build), test 2026; by week bucket; then DraftKings lines.
Shares (targets/carries) are unchanged."""
import json
import sys

import numpy as np
import pandas as pd
import nflreadpy as nfl

sys.path.insert(0, ".")
import odds as od
import props_model as pm

C = json.loads(open("model/coefs.json").read())
DIST = json.loads(open("model/dist_specs.json").read())
R = pd.read_pickle("/tmp/R_cap.pkl")
h = R["history"].copy(); q = R["qb_history"].copy()
h = h.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
played = (~h.upcoming).to_numpy()
K = ["game_id", "team"]


def decayed(df, col, lam, keys):
    out = np.zeros(len(df)); v = df[col].fillna(0).to_numpy(float)
    for idx in df.groupby(keys, sort=False).indices.values():
        a = 0.0
        for i in idx:
            out[i] = a; a = a * lam + v[i]
    return out


# ---- aDOT per player-week (earlier games, shrunk), league lines for ypt/cr vs aDOT
pb = nfl.load_pbp([2024, 2025, 2026]).select(["season", "week", "season_type", "receiver_player_id", "air_yards", "pass_attempt",
                                               "two_point_attempt"]).to_pandas()
pb = pb[(pb.season_type == "REG") & (pb.pass_attempt == 1) & (pb.two_point_attempt != 1) & pb.receiver_player_id.notna() & pb.air_yards.notna()]
aw = pb.groupby(["season", "receiver_player_id", "week"]).agg(ay=("air_yards", "sum"), n=("air_yards", "size")).reset_index().rename(columns={"receiver_player_id": "player_id"})
h = h.merge(aw, on=["season", "player_id", "week"], how="left").fillna({"ay": 0, "n": 0})
g = h.groupby(["player_id", "season"])
h["c_ay"] = g.ay.cumsum() - h.ay; h["c_n"] = g.n.cumsum() - h.n
lay = aw.groupby(["season", "player_id"])[["ay", "n"]].sum().reset_index(); lay["season"] += 1
h = h.merge(lay.rename(columns={"ay": "l_ay", "n": "l_n"}), on=["season", "player_id"], how="left").fillna({"l_ay": 0, "l_n": 0})
POSA = {"WR": 11.0, "TE": 7.0, "RB": 0.5}
h["adot"] = (h.c_ay + 0.5 * h.l_ay + 20 * h.pos.map(POSA).fillna(5)) / (h.c_n + 0.5 * h.l_n + 20)
fitd = h[played & (h.season == 2025) & (h.targets > 0)]
LINES = {}
for p_, d in fitd.groupby("pos"):
    X = np.c_[np.ones(len(d)), d.adot]; w = np.sqrt(d.targets.to_numpy(float))
    LINES[p_] = (np.linalg.lstsq(X * w[:, None], (d.receptions / d.targets) * w, rcond=None)[0],
                 np.linalg.lstsq(X * w[:, None], (d.receiving_yards / d.targets) * w, rcond=None)[0])

# ---- team context this season (earlier games), shrunk to league
tg = h[played].groupby(["season", "week", "game_id", "team"]).agg(ry=("receiving_yards", "sum"), rc=("receptions", "sum"),
                                                                  tt=("team_targets", "first"), cy=("rushing_yards", "sum"),
                                                                  tc=("team_carries", "first")).reset_index().sort_values(["team", "season", "week"])
lg_ypt = tg.ry.sum() / tg.tt.sum(); lg_cr = tg.rc.sum() / tg.tt.sum(); lg_ypc = tg.cy.sum() / tg.tc.sum()
gg = tg.groupby(["team", "season"])
for c in ["ry", "rc", "tt", "cy", "tc"]:
    tg["c" + c] = gg[c].cumsum() - tg[c]
tg["team_ypt_f"] = ((tg.cry + 150 * lg_ypt) / (tg.ctt + 150)) / lg_ypt
tg["team_cr_f"] = ((tg.crc + 150 * lg_cr) / (tg.ctt + 150)) / lg_cr
tg["team_ypc_f"] = ((tg.ccy + 120 * lg_ypc) / (tg.ctc + 120)) / lg_ypc
# upcoming games: full season so far
last = tg.groupby(["team", "season"]).apply(lambda d: pd.Series({"team_ypt_f": ((d.ry.sum() + 150 * lg_ypt) / (d.tt.sum() + 150)) / lg_ypt,
                                                                  "team_cr_f": ((d.rc.sum() + 150 * lg_cr) / (d.tt.sum() + 150)) / lg_cr,
                                                                  "team_ypc_f": ((d.cy.sum() + 120 * lg_ypc) / (d.tc.sum() + 120)) / lg_ypc})).reset_index()
h = h.merge(tg[["game_id", "team", "team_ypt_f", "team_cr_f", "team_ypc_f"]], on=K, how="left")
up = h.team_ypt_f.isna()
h.loc[up, ["team_ypt_f", "team_cr_f", "team_ypc_f"]] = h.loc[up, ["team", "season"]].merge(last, on=["team", "season"], how="left")[["team_ypt_f", "team_cr_f", "team_ypc_f"]].to_numpy()
for c in ["team_ypt_f", "team_cr_f", "team_ypc_f"]:
    h[c] = h[c].fillna(1.0)

# ---- context change: team change or starting-QB change vs last season's main QB
qs = q[q.played].groupby(["team", "season"]).qb_id.agg(lambda x: x.value_counts().index[0]).rename("main_qb").reset_index()
qs["season"] += 1
cur_qb = q[["game_id", "team", "qb_id"]].drop_duplicates(K)
h = h.merge(cur_qb, on=K, how="left").merge(qs, on=["team", "season"], how="left")
h["chg"] = (h.p_team.notna() & (h.p_team != h.team)) | (h.main_qb.notna() & (h.qb_id != h.main_qb))

# ---- per-game decayed sums for each half-life
HL = {"inf": 1.0, "8": 0.5 ** (1 / 8), "5": 0.5 ** (1 / 5)}
for nm, lam in HL.items():
    for c in ["targets", "receptions", "receiving_yards", "carries", "rushing_yards"]:
        h[f"d{nm}_{c}"] = decayed(h, c, lam, ["player_id", "season"]) if lam < 1 else h["c_" + c]
    h[f"dg{nm}"] = decayed(h.assign(one=1.0), "one", lam, ["player_id", "season"]) if lam < 1 else h.c_g.astype(float)


def est(d, G, H, ctx, chg):
    """returns est_cr, est_ypt, est_ypc for rows d"""
    pg = d.p_g.replace(0, np.nan)
    if G == "cur":
        sc = pd.Series(0.5, index=d.index)
    else:
        sc = (G / pg).clip(upper=1.0).fillna(0)          # last season worth G games (at most the whole season)
    if chg:
        sc = sc * np.where(d.chg, 0.5, 1.0)
    T, Rc, Y = d[f"d{H}_targets"], d[f"d{H}_receptions"], d[f"d{H}_receiving_yards"]
    Cr, Ry = d[f"d{H}_carries"], d[f"d{H}_rushing_yards"]
    if ctx:
        a = d.pos.map({p: v[0][0] for p, v in LINES.items()}); b = d.pos.map({p: v[0][1] for p, v in LINES.items()})
        c = d.pos.map({p: v[1][0] for p, v in LINES.items()}); e = d.pos.map({p: v[1][1] for p, v in LINES.items()})
        pcr = ((a + b * d.adot) * d.team_cr_f).clip(0.35, 0.92); pyt = ((c + e * d.adot) * d.team_ypt_f).clip(4, 13)
        pypc = pm.RB_YPC * d.team_ypc_f
    else:
        pcr, pyt, pypc = d.pos.map(pm.POS_CR), d.pos.map(pm.POS_YPT), pd.Series(pm.RB_YPC, index=d.index)
    cr = (Rc + sc * d.p_rec + pm.REC["k_cr"] * pcr) / (T + sc * d.p_tgt + pm.REC["k_cr"])
    yt = (Y + sc * d.p_yds + pm.REC["k_ypt"] * pyt) / (T + sc * d.p_tgt + pm.REC["k_ypt"])
    yc = (Ry + sc * d.p_ryds + pm.RUSH["k_ypc"] * pypc) / (Cr + sc * d.p_car + pm.RUSH["k_ypc"])
    return cr, yt, yc


# raw versions of the model's own formulas (so ratios carry its efficiency cuts)
w_ = pm.REC["w_prior"]
n0 = h.c_targets + w_ * h.p_tgt
raw_cr = (h.c_receptions + w_ * h.p_rec + pm.REC["k_cr"] * h.pos.map(pm.POS_CR)) / (n0 + pm.REC["k_cr"])
raw_yt = (h.c_receiving_yards + w_ * h.p_yds + pm.REC["k_ypt"] * h.pos.map(pm.POS_YPT)) / (n0 + pm.REC["k_ypt"])
h["m_rec"] = np.maximum(pm.apply(h, "receptions", C["receptions"]), 1e-3)
h["m_yds"] = np.maximum(pm.apply(h, "rec_yards", C["rec_yards"]), 1e-3)
h["m_ryd"] = np.maximum(pm.apply(h, "rush_yards", C["rush_yards"]), 1e-3)


def dev(y, m):
    y = np.asarray(y, float); m = np.maximum(np.asarray(m, float), 1e-3)
    return np.mean(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - (y - m)))


recv = played & h.pos.isin(["WR", "TE"]).to_numpy() & (h.E_tgt >= 1).to_numpy()
rbm = played & h.pos.eq("RB").to_numpy() & (h.E_car0 >= 2).to_numpy()
h["wkb"] = pd.cut(h.week, [0, 4, 8, 12, 18], labels=["wk1-4", "wk5-8", "wk9-12", "wk13+"])
rows, MU = [], {}
for G in ["cur", 6, 4, 2]:
    for H in ["inf", "8", "5"]:
        for ctx in [False, True]:
            for chg in ([False, True] if (G != "cur") else [False]):
                cr, yt, yc = est(h, G, H, ctx, chg)
                mr = h.m_rec * cr / raw_cr; my = h.m_yds * yt / raw_yt; mc = h.m_ryd * yc / h.est_ypc
                nm = f"G={G} H={H} ctx={'Y' if ctx else 'N'} chg={'Y' if chg else 'N'}"
                MU[nm] = (mr, my, mc)
                for per, m in [("train 2025", h.season == 2025), ("test 2026", h.season == 2026)]:
                    m = m.to_numpy()
                    rows.append(dict(v=nm, per=per, rec=dev(h.receptions[recv & m], mr[recv & m]), yds=dev(h.receiving_yards[recv & m], my[recv & m]),
                                     rush=dev(h.rushing_yards[rbm & m], mc[rbm & m]),
                                     yds_mae=np.abs(h.receiving_yards - my)[recv & m].mean(), rush_mae=np.abs(h.rushing_yards - mc)[rbm & m].mean()))
A = pd.DataFrame(rows).pivot_table(index="v", columns="per", values=["rec", "yds", "rush", "yds_mae", "rush_mae"])
A.columns = [f"{a} {b}" for a, b in A.columns]
base = "G=cur H=inf ctx=N chg=N"
pd.set_option("display.width", 250)
for comp in ["yds", "rec", "rush"]:
    s = A[[f"{comp} train 2025", f"{comp} test 2026"]].copy()
    s[f"{comp} train %"] = (s[f"{comp} train 2025"] / s.loc[base, f"{comp} train 2025"] - 1) * 100
    s[f"{comp} test %"] = (s[f"{comp} test 2026"] / s.loc[base, f"{comp} test 2026"] - 1) * 100
    print(f"\n== {comp} deviance (lower better), best 8 by train, plus current:")
    print(pd.concat([s.loc[[base]], s.sort_values(f"{comp} train 2025").head(8)]).round(4).to_string())
best = {c: A[f"{c} train 2025"].idxmin() for c in ["yds", "rec", "rush"]}
print("\nbest by train:", best)

# by week bucket, test 2026, current vs best
print("\n2026 by week, deviance (current -> best):")
for comp, idx, y, msk in [("yds", 1, "receiving_yards", recv), ("rec", 0, "receptions", recv), ("rush", 2, "rushing_yards", rbm)]:
    b0, b1 = MU[base][idx], MU[best[comp]][idx]
    out = {}
    for wb in ["wk1-4", "wk5-8", "wk9-12", "wk13+"]:
        m = msk & (h.season == 2026).to_numpy() & (h.wkb == wb).to_numpy()
        if m.sum():
            out[wb] = f"{dev(h[y][m], b0[m]):.3f} -> {dev(h[y][m], b1[m]):.3f} ({(dev(h[y][m], b1[m]) / dev(h[y][m], b0[m]) - 1) * 100:+.1f}%)"
    print(f"  {comp}: {out}")

# QB YPA: same idea (G, H; context = league)
qq = q[q.played | ~q.played].sort_values(["qb_id", "season", "week"]).reset_index(drop=True)
qq["att_"] = qq.attempts.fillna(0); qq["yds_"] = qq.passing_yards.fillna(0)
qrows = []
qq["mu0"] = pm.apply(qq, "pass_yards", C["pass_yards"])
hist = qq.c_att + qq.a1 + qq.a2
prior = qq.lg_ypa * np.where(hist >= 300, 1.0, 0.93)
QMU = {}
for G in ["cur", 6, 4, 2]:
    for H in ["inf", "8", "5"]:
        lam = HL[H]
        if lam < 1:
            dA = decayed(qq, "att_", lam, ["qb_id", "season"]); dY = decayed(qq, "yds_", lam, ["qb_id", "season"])
        else:
            dA, dY = qq.c_att.to_numpy(float), qq.c_yds.to_numpy(float)
        if G == "cur":
            s1, s2 = 0.5, 0.25
        else:
            s1 = np.clip(G / qq.g1.replace(0, np.nan), 0, 1).fillna(0).to_numpy(); s2 = 0.0
        e = (dY + s1 * qq.y1 + s2 * qq.y2 + pm.PASS["k_ypa"] * prior) / (dA + s1 * qq.a1 + s2 * qq.a2 + pm.PASS["k_ypa"])
        mu = qq.mu0 * e / qq.est_ypa
        QMU[f"G={G} H={H}"] = mu
        for per, m in [("train 2025", qq.season == 2025), ("test 2026", qq.season == 2026)]:
            m = (m & qq.played).to_numpy()
            qrows.append(dict(v=f"G={G} H={H}", per=per, dev=dev(qq.passing_yards[m], mu[m]), mae=np.abs(qq.passing_yards - mu)[m].mean()))
QA = pd.DataFrame(qrows).pivot_table(index="v", columns="per", values=["dev", "mae"])
print("\nQB passing yards:"); print(QA.round(3).to_string())
qbest = QA[("dev", "train 2025")].idxmin(); print("QB best by train:", qbest)

# ---- DraftKings: ratio of new to current, applied to graded projections
G0 = pd.read_pickle("/tmp/G_wx.pkl")
res = []
key = h[["game_id", "player_id"]].copy()
for vname, picks in [("current", {"yds": base, "rush": base}), ("best", {"yds": best["yds"], "rush": best["rush"]})]:
    key["ry"] = (MU[picks["yds"]][1] / h.m_yds).to_numpy(); key["rr"] = (MU[picks["rush"]][2] / h.m_ryd).to_numpy()
    k2 = key.drop_duplicates(["game_id", "player_id"])
    qk = qq[["game_id", "qb_id"]].assign(rq=(QMU[qbest if vname == "best" else "G=cur H=inf"] / qq.mu0).to_numpy()).rename(columns={"qb_id": "player_id"}).drop_duplicates(["game_id", "player_id"])
    x = G0.merge(k2, on=["game_id", "player_id"], how="left").merge(qk, on=["game_id", "player_id"], how="left")
    ratio = np.select([x.mkt == "Receiving", x.mkt == "RB rushing", x.mkt == "Passing"], [x.ry, x.rr, x.rq], 1.0)
    mu = x.mu * np.nan_to_num(ratio, nan=1.0)
    p = np.array([float(pm.p_over(DIST.get(dd, DIST["rush_yards"]), mm, l)) for dd, mm, l in zip(x.dist, mu, x.line)])
    e = p - x.book_p.to_numpy(); pick = np.where(e >= 0, "over", "under")
    dec = od.american_to_decimal(np.where(pick == "over", x.over, x.under))
    prof = np.where(x.result == "push", 0, np.where(x.result == pick, dec - 1, -1.0))
    for per, m in [("2025", x.season == 2025), ("2026 wk1-9", (x.season == 2026) & (x.wk < 10)), ("2026 wk10-13", (x.season == 2026) & (x.wk >= 10))]:
        for mk in ["Receiving", "RB rushing", "Passing"]:
            for lab, k in [("edge 5%+", np.abs(e) >= .05), ("20%+", np.abs(e) >= .2)]:
                kk = (m & (x.mkt == mk)).to_numpy() & k
                res.append(dict(v=vname, per=per, mkt=mk, bets=lab, n=int(kk.sum()), roi=prof[kk].mean() if kk.sum() else np.nan))
D = pd.DataFrame(res)
t = D.pivot_table(index=["per", "mkt", "bets"], columns="v", values="roi", sort=False).round(3)
n = D.pivot_table(index=["per", "mkt", "bets"], columns="v", values="n", sort=False)
print("\nDraftKings ROI (n): current vs best"); print(t.astype(str).add(" (").add(n.astype(int).astype(str)).add(")").to_string())
pd.to_pickle({"best": best, "qbest": qbest, "LINES": LINES}, "/tmp/eff_best.pkl")
# Dallas check
dal = h[h.upcoming & (h.team == "DAL")].sort_values("m_yds", ascending=False).head(3)
for nm in [base, best["yds"]]:
    print(nm, (MU[nm][1][dal.index]).round(1).tolist(), dal.name.tolist())
