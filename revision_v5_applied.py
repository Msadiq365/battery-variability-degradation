"""
revision_v5_applied.py  (NEXRES-D-26-00964, Section 2.7 / 3.5)

Applied analysis: renewable smoothing with three battery controllers, battery
life from cycle-based (Miner-type) superposition of fixed-rate fade, and a
Monte Carlo levelised cost (Schmidt et al. 2019 structure).

Usage:
    python revision_v5_applied.py path/to/SUN_Minute.csv [outdir]

Input: SAURAN Stellenbosch (SUN) 1-minute file. Row 2 holds the headers;
rows 1, 3 and 4 are logger metadata. Only 31 Oct to 26 Nov 2023 is used:
from 27 Nov the SunWM_Avg irradiance channel reads about 1,300 to 1,500 W/m2
at night (sensor fault), so later days are excluded.
"""
import sys, os
import numpy as np, pandas as pd
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "SUN_Minute.csv")
if not os.path.isfile(CSV):
    sys.exit(f"SUN_Minute.csv not found at: {CSV}\n"
             "Put it next to this script, or pass its full path, e.g.\n"
             '  python revision_v5_applied.py "C:\\BatteryStrorage\\Project2\\SUN_Minute.csv"')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "revision_outputs_v5")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 1. data
raw = pd.read_csv(CSV, skiprows=[0, 2, 3], low_memory=False)
raw["t"] = pd.to_datetime(raw["TmStamp"], format="%d/%m/%Y %H:%M:%S")
d = raw.set_index("t")[["SunWM_Avg", "AirTC_Avg", "WS_ms_S_WVT"]].apply(pd.to_numeric, errors="coerce")
d = d[~d.index.duplicated()].loc["2023-10-31":"2023-11-26"]
d = d.reindex(pd.date_range("2023-10-31 00:00", "2023-11-26 23:59", freq="1min"))
d = d.interpolate(limit=30, limit_direction="both")
ghi = d.SunWM_Avg.clip(lower=0).values
Ta = d.AirTC_Avg.values
ws = d.WS_ms_S_WVT.clip(lower=0).values

# PV: horizontal plane, derate 0.90, -0.4 %/K, NOCT 45 C, clipped at AC rating
Tc = Ta + ghi * (45 - 20) / 800
P_pv = np.clip(0.90 * ghi / 1000 * (1 - 0.004 * (Tc - 25)), 0, 1.0)
# Wind: shear exponent 1/7 from an assumed 10 m sensor to 80 m hub; generic curve
v = ws * (80 / 10) ** (1 / 7)
P_w = np.where(v < 3, 0, np.where(v < 12, (v**3 - 27) / (12**3 - 27), np.where(v <= 25, 1.0, 0)))
ndays = len(P_pv) / 1440

# ---------------------------------------------------------------- 2. control
RR, dt, SOCMIN, SOCMAX, ETA, TAU, TREST, PINV = 0.10, 1 / 60, 0.1, 0.9, 0.95, 10.0, 1.0, 1.0

def simulate(P, E, strat, ccap=None):
    """P, power in per unit of plant rating; E, battery energy in hours of rating.
    strat: 'EMA', 'RRC' or 'RRC_cap'. Battery power: + charge, - discharge."""
    n = len(P); Pg = np.zeros(n); Pb = np.zeros(n); cu = np.zeros(n); soc = np.zeros(n)
    s, ref, prev = 0.5, P[0], P[0]
    for t in range(n):
        p = P[t]
        psoc = (s - 0.5) * E / TREST                      # SOC restoring term
        if strat == "EMA":
            ref = ref + (p - ref) / TAU
            tgt = ref + psoc
        else:
            tgt = prev + np.clip(p + psoc - prev, -RR, RR)
        tgt = max(tgt, 0.0)                               # no grid import
        pb = p - tgt
        cmax = PINV if ccap is None else min(PINV, ccap * E)
        room_c = (SOCMAX - s) * E / (ETA * dt)
        room_d = (s - SOCMIN) * E * ETA / dt
        if pb > 0:
            b = min(pb, cmax, room_c, p)
            g = p - b
            c_ = max(g - tgt, 0.0) if strat == "RRC_cap" else 0.0   # curtail surplus
            g -= c_
        else:
            b = -min(-pb, PINV, room_d); g = p - b; c_ = 0.0
        s += (ETA * b * dt if b > 0 else b * dt / ETA) / E
        Pg[t], Pb[t], cu[t], soc[t], prev = g, b, c_, s, g
    return Pg, Pb, cu, soc

SIZES = {"15 min": 0.25, "30 min": 0.5, "1 h": 1.0}
STRATS = ["EMA", "RRC", "RRC_cap"]
sims, rows = {}, []
for src, P in [("PV", P_pv), ("Wind", P_w)]:
    for sz, E in SIZES.items():
        for st in STRATS:
            Pg, Pb, cu, soc = simulate(P, E, st, ccap=1.0 if st == "RRC_cap" else None)
            sims[(src, sz, st)] = (Pg, Pb, cu, soc)
            c = np.where(Pb > 0, Pb / E, 0.0); ch = Pb.clip(min=0) * dt; dis = (-Pb).clip(min=0) * dt
            rows.append(dict(source=src, size=sz, strategy=st,
                             viol_pct=100 * (np.abs(np.diff(Pg)) > RR + 1e-9).mean(),
                             EFC_day=ch.sum() / E / ndays,
                             frac_thru_gt1C=ch[c > 1 + 1e-9].sum() / max(ch.sum(), 1e-12),
                             max_C=c.max(), curtail_pct=100 * cu.sum() / P.sum(),
                             dis_per_day=dis.sum() / ndays, ch_per_day=ch.sum() / ndays))
res = pd.DataFrame(rows)

# ---------------------------------------------------------------- 3. degradation
# 1 - R = a n^b at the cycling rate, fixed cells (v4.1 log, section 1)
LAWS = {"pooled":  {1: (0.003585, 0.463), 2: (0.02401, 0.772), 3: (0.08218, 0.534)},
        "matched": {1: (0.003585, 0.463), 2: (0.01469, 0.830), 3: (0.07152, 0.546)}}
edges = np.arange(0, 4.01, 0.05); mids = (edges[:-1] + edges[1:]) / 2

def law(c, L, sub1):
    k = np.array([1, 2, 3.]); la = np.log([L[i][0] for i in (1, 2, 3)]); bb = np.array([L[i][1] for i in (1, 2, 3)])
    cc = np.clip(c, 1, 3); lna = np.interp(cc, k, la); b = np.interp(cc, k, bb)
    if sub1 == "extrap":                      # sensitivity only
        lo = c < 1; lna = np.where(lo, la[0] + (la[1] - la[0]) * (c - 1), lna); b = np.where(lo, bb[0], b)
    return np.exp(lna), b

def N80(w, L, sub1="floor", mult=1.0, thr=0.2):
    """Cycle-based superposition with a stationary rate mix w:
    loss(N) = sum_k w_k a_k N^b_k; returns N at 20 % loss."""
    a, b = law(mids, L, sub1); a = a * mult; m = w > 0
    return np.exp(brentq(lambda x: np.sum(w[m] * a[m] * np.exp(b[m] * x)) - thr, -5, 40))

mix = {}
for key, (Pg, Pb, cu, soc) in sims.items():
    E = SIZES[key[1]]; c = np.where(Pb > 0, Pb / E, 0); ch = Pb.clip(min=0)
    w, _ = np.histogram(c[c > 0], bins=edges, weights=ch[c > 0]); mix[key] = w / w.sum()
for s1 in ["floor", "extrap"]:
    res[f"N80_{s1}"] = [N80(mix[(r.source, r.size, r.strategy)], LAWS["pooled"], s1) for r in res.itertuples()]
    res[f"yrs_{s1}"] = res[f"N80_{s1}"] / (res.EFC_day * 365)

# ---------------------------------------------------------------- 4. Monte Carlo cost
rng = np.random.default_rng(2026); ND, T = 5000, 20
dr = dict(f=rng.uniform(73 / 117, 219 / 117, ND),   # regional factor, BNEF 2025 China-US range
          epc=rng.uniform(30, 60, ND),             # $/kWh installation and connection
          om=rng.uniform(0.015, 0.03, ND),         # fixed O&M, share of CAPEX per year
          r=rng.uniform(0.06, 0.10, ND),           # discount rate
          pel=rng.uniform(30, 60, ND),             # $/MWh value of charging/curtailed energy
          dec=rng.uniform(0.03, 0.07, ND),         # annual decline of replacement price
          cal=rng.uniform(10, 20, ND),             # calendar life, years
          law=rng.integers(0, 2, ND), mult=np.exp(rng.normal(0, 0.25, ND)))
CE, CP = 96.0, 56.0   # $/kWh and $/kW, solved from BNEF 2025 2-h (124) and 4-h (110) turnkey averages

mc = []
for r_ in res.itertuples():
    key = (r_.source, r_.size, r_.strategy); E = SIZES[r_.size] * 1000; Pk = PINV * 1000
    n80 = np.array([N80(mix[key], LAWS["pooled" if l == 0 else "matched"], "floor", m) for l, m in zip(dr["law"], dr["mult"])])
    cyc = n80 / (r_.EFC_day * 365); life = np.minimum(cyc, dr["cal"])
    capex = (CE * dr["f"] + dr["epc"]) * E + CP * dr["f"] * Pk
    yrs = np.arange(1, T + 1); disc = (1 + dr["r"][:, None]) ** (-yrs[None, :])
    Edis, Ech = r_.dis_per_day * 365, r_.ch_per_day * 365
    Eplant = (P_pv if r_.source == "PV" else P_w).sum() * dt / ndays * 365
    Ecur = r_.curtail_pct / 100 * Eplant
    rep = np.zeros(ND)
    for k in range(1, 40):
        tk = k * life; m = tk < T
        if not m.any(): break
        rep += np.where(m, CE * dr["f"] * E * (1 - dr["dec"]) ** tk * (1 + dr["r"]) ** (-tk), 0)
    cost = capex + (dr["om"] * capex)[:, None].__mul__(disc).sum(1) + (Ech * dr["pel"])[:, None].__mul__(disc).sum(1) + rep
    lcos = cost / (Edis * disc.sum(1))
    smooth = (cost + (Ecur * dr["pel"])[:, None].__mul__(disc).sum(1)) / (Eplant * disc.sum(1))
    q = lambda x: np.percentile(x, [5, 50, 95])
    mc.append(dict(source=key[0], size=key[1], strategy=key[2], life_med=np.median(life),
                   cyc_limited_pct=100 * (cyc < dr["cal"]).mean(), rep_med=np.median(np.floor((T - 1e-9) / life)),
                   LCOS_p5=q(lcos)[0], LCOS_med=q(lcos)[1], LCOS_p95=q(lcos)[2],
                   smooth_p5=q(smooth)[0], smooth_med=q(smooth)[1], smooth_p95=q(smooth)[2]))
out = res.merge(pd.DataFrame(mc), on=["source", "size", "strategy"])
out.to_csv(os.path.join(OUT, "Table_applied_results.csv"), index=False)
print(out[["source", "size", "strategy", "EFC_day", "frac_thru_gt1C", "curtail_pct", "life_med",
           "rep_med", "LCOS_med", "smooth_p5", "smooth_med", "smooth_p95"]].round(2).to_string(index=False))

# ---------------------------------------------------------------- 5. figure
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "savefig.dpi": 400,
                     "savefig.bbox": "tight"})
COL = {"EMA": "#c75b12", "RRC": "#2b6cb0", "RRC_cap": "#6b8e23"}
LAB = {"EMA": "EMA (τ = 10 min)", "RRC": "Ramp-rate control", "RRC_cap": "Ramp-rate + 1C charge cap"}
dd = np.abs(np.diff(P_pv, prepend=P_pv[0])).reshape(-1, 1440); day = int(np.argmax((dd > 0.1).sum(1)))
sl = slice(day * 1440 + 5 * 60, day * 1440 + 20 * 60); hrs = np.arange(sl.start, sl.stop) % 1440 / 60
szs = list(SIZES); x = np.arange(3); wd = 0.26
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.9)); (a, b), (c, e) = axs
a.plot(hrs, P_pv[sl], color="0.65", lw=0.8)
for st in ["EMA", "RRC"]: a.plot(hrs, sims[("PV", "15 min", st)][0][sl], color=COL[st], lw=1.1)
a.text(5.2, 0.9, "grey: raw PV output", fontsize=7, color="0.45", va="top")
a.set(xlabel="Local time (h)", ylabel="Grid export (per unit of rating)", title="Both controllers meet the 10%/min limit")
for st in ["EMA", "RRC"]:
    Pb = sims[("PV", "15 min", st)][1][sl]; b.plot(hrs, np.where(Pb > 0, Pb / 0.25, 0), color=COL[st], lw=0.9)
b.axhline(1, color="0.3", ls="--", lw=0.7); b.text(19.9, 1.03, "1C", ha="right", va="bottom", fontsize=7, color="0.3")
b.set(xlabel="Local time (h)", ylabel="Charge rate, 15-min battery (C)", title="EMA charges far more often")
for i, st in enumerate(STRATS):
    y = [res.query("source=='PV' and size==@s and strategy==@st").EFC_day.iloc[0] for s in szs]
    c.bar(x + (i - 1) * wd, y, wd, color=COL[st], label=LAB[st])
c.set_xticks(x); c.set_xticklabels(szs)
c.set(xlabel="Battery energy (hours of plant rating)", ylabel="Equivalent full cycles per day",
      title="PV: EMA cycles the battery about 5.5× more")
for i, st in enumerate(STRATS):
    for j, src in enumerate(["PV", "Wind"]):
        q_ = out.query("source==@src and size=='15 min' and strategy==@st").iloc[0]
        e.errorbar(j + (i - 1) * 0.26, q_.smooth_med, yerr=[[q_.smooth_med - q_.smooth_p5], [q_.smooth_p95 - q_.smooth_med]],
                   fmt="o", color=COL[st], ms=5, capsize=2, lw=1)
e.set_yscale("log"); e.set_xticks([0, 1]); e.set_xticklabels(["PV", "Wind"]); e.set_xlim(-0.6, 1.6)
e.yaxis.set_major_locator(FixedLocator([3, 10, 30, 100, 300]))
e.yaxis.set_major_formatter(FixedFormatter(["3", "10", "30", "100", "300"])); e.yaxis.set_minor_locator(NullLocator())
e.set(ylabel="Smoothing cost ($/MWh of output)", title="15-min battery cost (median, 5–95%)")
e.text(0.02, 0.97, "↓ lower = better", transform=e.transAxes, fontsize=8, color="0.45", va="top")
for ax, l, dx in zip([a, b, c, e], "abcd", [-0.18, -0.18, -0.18, -0.26]):
    ax.text(dx, 1.02, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
h, l_ = c.get_legend_handles_labels()
fig.legend(h, l_, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(os.path.join(OUT, "Fig_E_applied.png"))
print("done:", OUT)
