"""Team consistency (research): shares that add up, and receivers tied to the QB.
Variants, applied on top of the current projections (multiplicative, so each changes mu by a ratio):
  V0 current
  V1 caps: each team-game's target shares scaled to sum <= CAP_T, carry shares to <= CAP_C
  V2 V1 + receiver volume = TPA x QB projected attempts (TPA = team targets per attempt, league ~0.97)
  V3 V2 + receptions: receivers' catch rates scaled so team receptions = QB projected completions x capture
  V4 V3 + yards: receivers' yards pulled halfway toward QB projected passing yards x capture
Evaluated on 2025 and 2026 (accuracy) and DraftKings lines (2025-26, and 2026 wk 10-13)."""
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
R = pd.read_pickle("/tmp/R_now.pkl")
h = R["history"].copy(); q = R["qb_history"].copy()
h = h[h.season >= 2025]; q = q[q.season >= 2025]
K = ["game_id", "team"]

# ---- QB completion-rate estimate (same blend as YPA: this season + last, shrunk to league)
ps = nfl.load_player_stats([2023, 2024, 2025, 2026]).to_pandas()
ps = ps[(ps.season_type == "REG") & (ps.position == "QB")][["player_id", "season", "week", "completions", "attempts"]]
ps = ps.sort_values(["player_id", "season", "week"])
g = ps.groupby(["player_id", "season"])
ps["c_cmp"] = g.completions.cumsum() - ps.completions; ps["c_a"] = g.attempts.cumsum() - ps.attempts
full = ps.groupby(["player_id", "season"])[["completions", "attempts"]].sum().reset_index(); full["season"] += 1
ps = ps.merge(full.rename(columns={"completions": "p_cmp", "attempts": "p_a"}), on=["player_id", "season"], how="left").fillna({"p_cmp": 0, "p_a": 0})
LG_CP = ps.completions.sum() / ps.attempts.sum()
ps["est_cp"] = (ps.c_cmp + 0.5 * ps.p_cmp + 100 * LG_CP) / (ps.c_a + 0.5 * ps.p_a + 100)
q = q.merge(ps[["player_id", "season", "week", "est_cp"]].rename(columns={"player_id": "qb_id"}), on=["qb_id", "season", "week"], how="left")
q["est_cp"] = q.est_cp.fillna(LG_CP)
q["qb_mu"] = pm.apply(q, "pass_yards", C["pass_yards"])
# QB volume: est_team_att x the model's pass-yards multipliers on attempts is not separable; use est_team_att
QT = q.groupby(K).agg(att=("est_team_att", "first"), cp=("est_cp", "first"), qb_mu=("qb_mu", "first"),
                      team_att_act=("attempts", "sum"))
h = h.join(QT, on=K)

# ---- baseline means
h["m_rec"] = pm.apply(h, "receptions", C["receptions"]); h["m_yds"] = pm.apply(h, "rec_yards", C["rec_yards"])
h["m_car"] = pm.apply(h, "carries", C["carries"]); h["m_ryd"] = pm.apply(h, "rush_yards", C["rush_yards"])

# ---- calibration constants from history (2025 played games only, to avoid using the test weeks)
pl = h[~h.upcoming & (h.season == 2025)]
tg = pl.groupby(K).agg(tt=("team_targets", "first"), tc=("team_carries", "first"), a_t=("targets", "sum"), a_c=("carries", "sum"),
                       rec=("receptions", "sum"), yds=("receiving_yards", "sum"))
CAP_T = float((tg.a_t / tg.tt).clip(upper=1).mean())          # share of targets that go to players we project
CAP_C = float((tg.a_c / tg.tc).clip(upper=1).mean())
pa = q[q.played & (q.season == 2025)].groupby(K).agg(att=("attempts", "sum"), py=("passing_yards", "sum"))
j = tg.join(pa, how="inner")
TPA = float(j.tt.sum() / j.att.sum())
REC_CAP = CAP_T                                                # receptions by projected players / completions
YDS_CAP = float(j.yds.sum() / j.py.sum()) * CAP_T / CAP_T      # receiving yds per passing yd (projected players)
print(f"CAP_T {CAP_T:.3f}  CAP_C {CAP_C:.3f}  targets/attempt {TPA:.3f}  rec yds / pass yds {YDS_CAP:.3f}  league comp% {LG_CP:.3f}")

h["tsum"] = h.groupby(K).tshare_adj.transform("sum"); h["csum"] = h.groupby(K).cshare_adj.transform("sum")
f_t = np.where(h.tsum > CAP_T, CAP_T / h.tsum, 1.0)
f_c = np.where(h.csum > CAP_C, CAP_C / h.csum, 1.0)
V = {}
V["V0 current"] = dict(rec=h.m_rec, yds=h.m_yds, car=h.m_car, ryd=h.m_ryd)
V["V1 caps"] = dict(rec=h.m_rec * f_t, yds=h.m_yds * f_t, car=h.m_car * f_c, ryd=h.m_ryd * f_c)
# V2: team volume from the QB
vol = np.where(h.att.notna(), TPA * h.att / h.est_team_tpg, 1.0)
V["V2 +QB volume"] = dict(rec=V["V1 caps"]["rec"] * vol, yds=V["V1 caps"]["yds"] * vol, car=V["V1 caps"]["car"], ryd=V["V1 caps"]["ryd"])
# V3: receptions tie to completions
r2 = V["V2 +QB volume"]["rec"]
srec = r2.groupby([h.game_id, h.team]).transform("sum")
target_rec = h.att * h.cp * REC_CAP
f_r = np.where(h.att.notna(), target_rec / srec, 1.0)
V["V3 +completions"] = dict(rec=r2 * f_r, yds=V["V2 +QB volume"]["yds"], car=V["V1 caps"]["car"], ryd=V["V1 caps"]["ryd"])
# V4: yards pulled halfway to QB
y3 = V["V3 +completions"]["yds"]
syd = y3.groupby([h.game_id, h.team]).transform("sum")
f_y = np.where(h.qb_mu.notna(), (h.qb_mu * YDS_CAP / syd) ** 0.5, 1.0)
V["V4 +yards half"] = dict(rec=V["V3 +completions"]["rec"], yds=y3 * f_y, car=V["V1 caps"]["car"], ryd=V["V1 caps"]["ryd"])
y3f = y3 * np.where(h.qb_mu.notna(), h.qb_mu * YDS_CAP / syd, 1.0)
V["V5 +yards full"] = dict(rec=V["V3 +completions"]["rec"], yds=y3f, car=V["V1 caps"]["car"], ryd=V["V1 caps"]["ryd"])


def dev(y, m):
    y = np.asarray(y, float); m = np.maximum(np.asarray(m, float), 1e-3)
    return np.mean(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - (y - m)))


pd.set_option("display.width", 240)
ok = ~h.upcoming
recv = ok & h.pos.isin(["WR", "TE"]) & (h.E_tgt >= 1)
rb = ok & h.pos.eq("RB") & (h.E_car0 >= 2)
rows = []
for nm, v in V.items():
    for per, m in [("2025", h.season == 2025), ("2026", h.season == 2026), ("2026 wk10-13", (h.season == 2026) & (h.week >= 10))]:
        rows.append({"variant": nm, "period": per,
                     "rec MAE": np.abs(h.receptions - v["rec"])[recv & m].mean(), "rec dev": dev(h.receptions[recv & m], v["rec"][recv & m]),
                     "yds MAE": np.abs(h.receiving_yards - v["yds"])[recv & m].mean(), "yds dev": dev(h.receiving_yards[recv & m], v["yds"][recv & m]),
                     "rush MAE": np.abs(h.rushing_yards - v["ryd"])[rb & m].mean(), "car MAE": np.abs(h.carries - v["car"])[rb & m].mean(),
                     "rec bias %": (h.receptions[recv & m].sum() / v["rec"][recv & m].sum() - 1) * 100,
                     "yds bias %": (h.receiving_yards[recv & m].sum() / v["yds"][recv & m].sum() - 1) * 100})
A = pd.DataFrame(rows)
for per in ["2025", "2026", "2026 wk10-13"]:
    print(f"\n{per}:"); print(A[A.period == per].drop(columns="period").set_index("variant").round(3).to_string())

# team-level consistency check (upcoming week)
up = h[h.upcoming]
for nm in ["V0 current", "V5 +yards full"]:
    v = V[nm]
    t = pd.DataFrame({"tsh": (up.tshare_adj * (1 if nm == "V0 current" else f_t[h.upcoming])).groupby([up.game_id, up.team]).sum(),
                      "csh": (up.cshare_adj * (1 if nm == "V0 current" else f_c[h.upcoming])).groupby([up.game_id, up.team]).sum(),
                      "rec": v["rec"][h.upcoming].groupby([up.game_id, up.team]).sum(), "yds": v["yds"][h.upcoming].groupby([up.game_id, up.team]).sum()}).join(QT)
    t["cmp"] = t.att * t.cp
    print(f"\nUpcoming, {nm}: share sums max T {t.tsh.max():.3f} C {t.csh.max():.3f}; receptions/completions median {(t.rec / t.cmp).median():.3f}; rec yds/QB yds median {(t.yds / t.qb_mu).median():.3f}")
    if "DAL" in up.team.values:
        print(t.loc[pd.IndexSlice[:, "DAL"], :].round(2).to_string())

# ---- DraftKings: apply each variant's ratio to the graded projections
G = pd.read_pickle("/tmp/G_wx.pkl")
G = G[G.mkt.isin(["Receiving", "RB rushing"])].copy()
key = h[["game_id", "player_id"]].copy()
res = []
for nm, v in V.items():
    key["ry"] = (v["yds"] / h.m_yds).to_numpy(); key["rr"] = (v["ryd"] / h.m_ryd).to_numpy()
    x = G.merge(key.drop_duplicates(["game_id", "player_id"]), on=["game_id", "player_id"], how="left")
    ratio = np.where(x.mkt == "Receiving", x.ry, x.rr); ratio = np.nan_to_num(ratio, nan=1.0)
    mu = x.mu * ratio
    p = np.array([float(pm.p_over(DIST.get(dd, DIST["rush_yards"]), mm, l)) for dd, mm, l in zip(x.dist, mu, x.line)])
    e = p - x.book_p.to_numpy(); pick = np.where(e >= 0, "over", "under")
    dec = od.american_to_decimal(np.where(pick == "over", x.over, x.under))
    prof = np.where(x.result == "push", 0, np.where(x.result == pick, dec - 1, -1.0))
    win = np.where(x.result == "push", np.nan, (x.result == pick).astype(float))
    for per, m in [("2025", x.season == 2025), ("2026 wk1-9", (x.season == 2026) & (x.wk < 10)), ("2026 wk10-13", (x.season == 2026) & (x.wk >= 10))]:
        m = m.to_numpy()
        for lab, k in [("edge 5%+", np.abs(e) >= .05), ("unders 20%+", -e >= .2), ("overs 5%+", e >= .05),
                       ("rec 20%+ (both sides)", (np.abs(e) >= .2) & (x.mkt == "Receiving").to_numpy())]:
            kk = m & k
            res.append(dict(variant=nm, period=per, bets=lab, n=int(kk.sum()), hit=np.nanmean(win[kk]), roi=prof[kk].mean()))
D = pd.DataFrame(res)
print("\nDraftKings receiving + RB rushing yards, ROI:")
print(D.pivot_table(index=["period", "bets"], columns="variant", values="roi", sort=False).round(3).to_string())
print(D.pivot_table(index=["period", "bets"], columns="variant", values="n", sort=False).to_string())
print("\n--- which side is right? 2025-26 played team-games")
t = h[ok].groupby(K).agg(Etgt=("E_tgt", "sum"), tt=("team_targets", "first"), m_rec0=("m_rec", "sum"), rec=("receptions", "sum"),
                         m_yds0=("m_yds", "sum"), yds=("receiving_yards", "sum")).join(QT)
t["Etgt1"] = (h.E_tgt * f_t)[ok].groupby([h.game_id[ok], h.team[ok]]).sum()
t["rec1"] = V["V1 caps"]["rec"][ok].groupby([h.game_id[ok], h.team[ok]]).sum()
t["yds1"] = V["V1 caps"]["yds"][ok].groupby([h.game_id[ok], h.team[ok]]).sum()
pa2 = q[q.played].groupby(K).agg(att_act=("attempts", "sum"), cmp_act=("passing_yards", "size"), py=("passing_yards", "sum"))
t = t.join(pa2)
t = t.dropna(subset=["att", "att_act"])
print("team targets: model V0 %.1f, V1 %.1f, actual %.1f | QB attempts: model %.1f, actual %.1f (x TPA %.1f)" % (t.Etgt.mean(), t.Etgt1.mean(), t.tt.mean(), t.att.mean(), t.att_act.mean(), TPA * t.att.mean()))
print("MAE team targets: receivers V1 %.2f vs QB-based %.2f" % (np.abs(t.tt - t.Etgt1).mean(), np.abs(t.tt - TPA * t.att).mean()))
print("team receptions: V0 %.1f V1 %.1f QB-based %.1f actual %.1f" % (t.m_rec0.mean(), t.rec1.mean(), (t.att * t.cp * REC_CAP).mean(), t.rec.mean()))
print("MAE team receptions: V1 %.2f vs QB-based %.2f" % (np.abs(t.rec - t.rec1).mean(), np.abs(t.rec - t.att * t.cp * REC_CAP).mean()))
print("team rec yds: V0 %.1f V1 %.1f QB-based %.1f actual %.1f; MAE V1 %.1f QB %.1f avg %.1f" % (t.m_yds0.mean(), t.yds1.mean(), (t.qb_mu * YDS_CAP).mean(), t.yds.mean(),
      np.abs(t.yds - t.yds1).mean(), np.abs(t.yds - t.qb_mu * YDS_CAP).mean(), np.abs(t.yds - (t.yds1 + t.qb_mu * YDS_CAP) / 2).mean()))
print("after V1, upcoming: receivers' targets / (TPA x QB att) median %.3f; receptions / (QB cmp x cap) median %.3f; yds / (QB yds x ratio) median %.3f" % (
      ((h.E_tgt * f_t)[h.upcoming].groupby([h.game_id[h.upcoming], h.team[h.upcoming]]).sum() / (TPA * QT.att)).dropna().median(),
      (V["V1 caps"]["rec"][h.upcoming].groupby([h.game_id[h.upcoming], h.team[h.upcoming]]).sum() / (QT.att * QT.cp * REC_CAP)).dropna().median(),
      (V["V1 caps"]["yds"][h.upcoming].groupby([h.game_id[h.upcoming], h.team[h.upcoming]]).sum() / (QT.qb_mu * YDS_CAP)).dropna().median()))
