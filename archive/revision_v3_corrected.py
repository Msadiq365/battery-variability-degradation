"""
revision_v3_corrected.py
Corrected feature extraction and re-analysis for NEXRES-D-26-00964.

WHY THIS EXISTS
  Section G showed that each cell has two workbooks that BOTH start at
  Cycle_Index 1:
    * first-20-cycle workbook : 21 slow characterisation cycles
      (about 15,000 rows per cycle, same in every group)
    * cycles workbook          : 101 protocol cycles (the actual test)
  The v2 pipeline concatenated them and grouped by Cycle_Index, so cycles
  1 to 21 mixed a slow cycle with a protocol cycle. Consequences:
    * sigma(Ic) of fixed cells was an artefact (true value about 0)
    * Q0 came from the slow cycles and D contained the step from slow-rate
      to high-rate capacity at cycle 21, not only degradation
  This script keeps the two workbooks apart.

WHAT IT COMPUTES (per cell)
  Q_ref        mean discharge capacity of slow cycles 2 to 6 (first-20 file)
  per protocol cycle: CC charge level (median charge current), level label
                      (1C/2C/3C with 1C = C1_AMPS), discharge capacity
  mu_rate      mean CC charge current over protocol cycles 2 to 101
  sigma_rate   SD of the per-cycle CC charge current (between-cycle)
  n_switch     number of charge-level changes
  frac_1C/2C/3C  fraction of protocol cycles at each level
  D_raw        -OLS slope of protocol discharge capacity vs cycle,
               in % of Q_ref per cycle
  D_log        -slope of ln(capacity), level dummies: fractional fade, %/cycle
  D_adj        same slope but with charge-level dummies in the regression,
               so capacity steps caused by switching rate are not counted
               as fade (identical to D_raw for fixed cells)

ANALYSES
  1  Summary by group
  2  Fixed cells: fade vs charge and discharge C-rate
  3  Arbitrary cells: D_adj vs mu_rate, sigma_rate, n_switch (+ partials)
  4  Linear damage superposition (Miner-type) test: does an arbitrary
     cell fade as predicted from the time it spent at each charge rate,
     using fade rates of fixed cells?
  5  All cells: LOO-CV of D_adj with mu_rate, sigma_rate, both
     (discharge rate as covariate)

RUN
  python revision_v3_corrected.py
  (needs revision_outputs/raw_cache.pkl from revision_diagnostics_G.py and
   battery_analysis_pipeline_v2.py in the same folder)
Outputs: revision_outputs/v3_* files and figures.
"""

import os
import sys
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings("ignore")

OUT_DIR = "./revision_outputs"
CACHE = os.path.join(OUT_DIR, "raw_cache.pkl")
C1_AMPS = 2.4          # 1C charge current implied by the fixed 1C cells (G4)
MIN_PROTOCOL_CYCLES = 40

try:
    import battery_analysis_pipeline_v2 as v2
except ImportError:
    sys.exit("ERROR: put this script next to battery_analysis_pipeline_v2.py")


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.o = sys.stdout
    def write(self, s):
        self.o.write(s); self.f.write(s); self.o.flush(); self.f.flush()
    def flush(self):
        self.o.flush(); self.f.flush()


def header(t):
    print("\n" + "=" * 72 + "\n" + t + "\n" + "=" * 72)


def c_rate(label):
    """'3C' -> 3.0"""
    try:
        return float(str(label).replace("C", ""))
    except ValueError:
        return np.nan


# -----------------------------------------------------------------------------
# Per-cycle summary of ONE workbook (no merging)
# -----------------------------------------------------------------------------

def per_cycle(df):
    rows = []
    for cyc, g in df.groupby("Cycle_Index"):
        I = g["Current(A)"]
        cap = g["Capacity(Ah)"]
        ch, dis = I > 0.05, I < -0.05
        r = {"cycle": int(cyc)}
        if ch.sum() > 2:
            r["cc_charge_A"] = float(np.median(I[ch]))
            r["mean_charge_A"] = float(I[ch].mean())
        if dis.sum() > 2:
            r["discharge_A"] = float(np.median(-I[dis]))
            r["Qdis"] = float(cap[dis].max() - cap[dis].min())
        rows.append(r)
    return pd.DataFrame(rows)


def fade_slope(s, with_levels, log=False):
    """-slope of Qdis (or ln Qdis) vs cycle, optionally with level dummies.
    log=True gives the fractional fade per cycle, independent of the
    capacity level a cell happens to deliver at its test rate."""
    X = s[["cycle"]].astype(float)
    if with_levels and s["level"].nunique() > 1:
        X = pd.concat([X, pd.get_dummies(s["level"], drop_first=True,
                                         dtype=float)], axis=1)
    y = np.log(s["Qdis"].clip(lower=1e-3).values) if log else s["Qdis"].values
    m = LinearRegression().fit(X.values, y)
    return -m.coef_[0]


# -----------------------------------------------------------------------------
# Feature extraction
# -----------------------------------------------------------------------------

def extract(raw):
    feats, series = [], []
    for bid, r in sorted(raw.items()):
        meta = v2.BATTERY_META.get(bid)
        if meta is None or r["cycles"] is None or r["first20"] is None:
            print(f"  #{bid}: missing a workbook, skipped")
            continue
        charge_lbl, dis_lbl, _, ftype = meta
        ref = per_cycle(r["first20"]).dropna(subset=["Qdis"])
        ref = ref[ref.cycle.between(2, 6)]
        Q_ref = ref.Qdis.mean()

        s = per_cycle(r["cycles"]).dropna(subset=["Qdis", "cc_charge_A"])
        s = s[s.cycle >= 2].copy()
        if len(s) < MIN_PROTOCOL_CYCLES:
            print(f"  #{bid}: only {len(s)} protocol cycles, skipped")
            continue
        s["level"] = np.clip(np.round(s.cc_charge_A / C1_AMPS), 1, 3).astype(int)
        s["battery_id"] = bid
        series.append(s)

        lv = s["level"].values
        f = dict(battery_id=bid, folder_type=ftype,
                 group="arbitrary" if ftype == "arb" else f"fixed_{charge_lbl}",
                 charge_label=charge_lbl, discharge_label=dis_lbl,
                 discharge_C=c_rate(dis_lbl),
                 Q_ref=Q_ref,
                 Q_proto_start=s.Qdis.head(5).mean(),
                 mu_rate=s.cc_charge_A.mean(),
                 sigma_rate=s.cc_charge_A.std(),
                 mu_C=s.level.mean(),
                 n_switch=int((np.diff(lv) != 0).sum()),
                 frac_1C=(lv == 1).mean(), frac_2C=(lv == 2).mean(),
                 frac_3C=(lv == 3).mean(),
                 n_cycles=len(s))
        f["D_raw"] = fade_slope(s, False) / Q_ref * 100
        f["D_adj"] = fade_slope(s, True) / Q_ref * 100
        f["D_log"] = fade_slope(s, True, log=True) * 100   # % per cycle, relative
        feats.append(f)
    df = pd.DataFrame(feats)

    # Same pre-specified Q_ref outlier rule as before (> 2 SD within group type)
    keep = []
    for ft, g in df.groupby("folder_type"):
        lo, hi = g.Q_ref.mean() - 2 * g.Q_ref.std(), g.Q_ref.mean() + 2 * g.Q_ref.std()
        out = g[~g.Q_ref.between(lo, hi)].battery_id.tolist()
        if out:
            print(f"  Q_ref outliers excluded [{ft}]: {out}")
        keep.append(g[g.Q_ref.between(lo, hi)])
    df = pd.concat(keep).sort_values("battery_id").reset_index(drop=True)
    return df, pd.concat(series, ignore_index=True)


# -----------------------------------------------------------------------------
# Analyses
# -----------------------------------------------------------------------------

def partial_r(x, y, Z):
    Z = np.column_stack([Z]) if np.ndim(Z) == 1 else Z
    rx = x - LinearRegression().fit(Z, x).predict(Z)
    ry = y - LinearRegression().fit(Z, y).predict(Z)
    r, _ = stats.pearsonr(rx, ry)
    dof = len(x) - 2 - Z.shape[1]
    t = r * np.sqrt(dof / max(1 - r * r, 1e-12))
    return r, 2 * (1 - stats.t.cdf(abs(t), dof))


def loo_r2(X, y):
    pred = np.empty(len(y))
    for i in range(len(y)):
        tr = np.delete(np.arange(len(y)), i)
        pred[i] = LinearRegression().fit(X[tr], y[tr]).predict(X[[i]])[0]
    return r2_score(y, pred), np.sqrt(mean_squared_error(y, pred))


def analyses(df, metric="D_adj"):
    df = df.assign(D_adj=df[metric])
    print(f"\n######## METRIC: {metric} ########")
    header("1. SUMMARY BY GROUP")
    print(f"  Cells: {len(df)}")
    cols = ["Q_ref", "Q_proto_start", "mu_rate", "sigma_rate", "n_switch",
            "D_raw", "D_adj"]
    if "D_log" in df.columns:
        cols.append("D_log")
    print(df.groupby("group")[cols].agg(["mean", "std", "count"])
          .round(4).to_string())
    print(f"\n  Q_ref over all cells: mean {df.Q_ref.mean():.3f} Ah, "
          f"CV {df.Q_ref.std() / df.Q_ref.mean() * 100:.2f}%")

    fx = df[df.folder_type == "fixed"]
    header("2. FIXED CELLS: FADE vs CHARGE AND DISCHARGE RATE")
    fx = fx.assign(charge_C=fx.charge_label.map(c_rate))
    print(fx[["battery_id", "charge_label", "discharge_label", "D_adj",
              "Q_proto_start"]].sort_values(["charge_label", "discharge_label"])
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if len(fx) >= 5:
        X = fx[["charge_C", "discharge_C"]].values
        m = LinearRegression().fit(X, fx.D_adj.values)
        print(f"\n  OLS D_adj = {m.intercept_:.4f} + {m.coef_[0]:.4f}*charge_C "
              f"+ {m.coef_[1]:.4f}*discharge_C  "
              f"(R2 = {m.score(X, fx.D_adj.values):.3f})")
        groups = [g.D_adj.values for _, g in fx.groupby("charge_label")]
        if len(groups) > 1:
            F, p = stats.f_oneway(*groups)
            print(f"  One-way ANOVA of D_adj by charge rate: F = {F:.2f}, p = {p:.3g}")

    a = df[df.folder_type == "arb"]
    header(f"3. ARBITRARY CELLS ONLY (n = {len(a)})")
    for col in ["mu_rate", "sigma_rate", "n_switch", "frac_3C"]:
        r, p = stats.pearsonr(a[col], a.D_adj)
        rho, ps = stats.spearmanr(a[col], a.D_adj)
        print(f"  {col:10s}: range {a[col].min():.3f} to {a[col].max():.3f} | "
              f"r = {r:6.3f} (p = {p:.3g}) | rho = {rho:6.3f} (p = {ps:.3g})")
    r, p = partial_r(a.sigma_rate.values, a.D_adj.values, a.mu_rate.values)
    print(f"  sigma_rate | mu_rate : partial r = {r:.3f} (p = {p:.3g})")
    r, p = partial_r(a.n_switch.values.astype(float), a.D_adj.values,
                     a.mu_rate.values)
    print(f"  n_switch   | mu_rate : partial r = {r:.3f} (p = {p:.3g})")
    print(f"  D_raw vs D_adj in arbitrary cells: mean {a.D_raw.mean():.4f} vs "
          f"{a.D_adj.mean():.4f} %/cycle")

    header("4. LINEAR DAMAGE SUPERPOSITION TEST (arbitrary vs fixed-cell rates)")
    pred = None
    if len(fx) >= 5:
        X = fx[["charge_C", "discharge_C"]].values
        m = LinearRegression().fit(X, fx.D_adj.values)
        # Fade rate of a fixed cell at each charge level, discharge as in arb (3C)
        def rate_at(k, dis):
            return m.predict(np.array([[k, dis]]))[0]
        # Prefer observed fixed-cell means at matching discharge rate if present
        obs = fx.groupby(["charge_C", "discharge_C"]).D_adj.mean()
        lev_rate = {}
        by_charge = fx.groupby("charge_C").D_adj.mean()
        for k in (1, 2, 3):
            key = (float(k), 3.0)
            if key in obs.index:
                lev_rate[k], src = obs[key], "observed, 3C discharge"
            elif float(k) in by_charge.index:
                lev_rate[k], src = by_charge[float(k)], "observed, other discharge rates"
            else:
                lev_rate[k], src = rate_at(k, 3.0), "OLS prediction"
            print(f"  Reference fade at {k}C charge / 3C discharge: "
                  f"{lev_rate[k]:.4f} %/cycle ({src})")
        pred = (a.frac_1C * lev_rate[1] + a.frac_2C * lev_rate[2]
                + a.frac_3C * lev_rate[3])
        resid = a.D_adj - pred
        t, p = stats.ttest_1samp(resid, 0.0)
        w, pw = stats.wilcoxon(resid)
        print(f"\n  Arbitrary observed D_adj mean = {a.D_adj.mean():.4f}, "
              f"superposition prediction mean = {pred.mean():.4f} %/cycle")
        print(f"  Residual (observed - predicted): mean {resid.mean():.4f}, "
              f"SD {resid.std():.4f}; t = {t:.2f}, p = {p:.3g}; "
              f"Wilcoxon p = {pw:.3g}")
        r, pr = stats.pearsonr(a.n_switch, resid)
        print(f"  Residual vs n_switch: r = {r:.3f} (p = {pr:.3g})")
        print("  Note: positive residual = arbitrary cells fade FASTER than the")
        print("  time-weighted fixed-rate expectation (a switching penalty);")
        print("  negative = slower (a switching benefit).")

    header("5. ALL CELLS: LOO-CV OF D_adj (OLS, discharge rate included)")
    y = df.D_adj.values
    for name, cols in [("discharge_C only", ["discharge_C"]),
                       ("mu_rate + discharge", ["mu_rate", "discharge_C"]),
                       ("sigma_rate + discharge", ["sigma_rate", "discharge_C"]),
                       ("mu + sigma + discharge",
                        ["mu_rate", "sigma_rate", "discharge_C"])]:
        r2, rmse = loo_r2(df[cols].values, y)
        print(f"  {name:24s}: LOO R2 = {r2:7.3f}, RMSE = {rmse:.4f}")
    return pred


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------

LEVEL_COL = {1: "#2CA02C", 2: "#F7B731", 3: "#D62728"}
GROUP_COL = {"arbitrary": "#3A7DC9", "fixed_1C": "#2CA02C",
             "fixed_2C": "#F7B731", "fixed_3C": "#E07B39"}


def figures(df, series, pred):
    ex = [1, 44, 32, 6]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, bid in zip(axes.ravel(), ex):
        s = series[series.battery_id == bid]
        if s.empty:
            continue
        for k, col in LEVEL_COL.items():
            sub = s[s.level == k]
            ax.scatter(sub.cycle, sub.Qdis, s=10, color=col, label=f"{k}C charge")
        row = df[df.battery_id == bid]
        if len(row):
            ax.axhline(row.Q_ref.iloc[0], ls="--", color="grey", lw=1,
                       label="Q_ref (slow cycles)")
        ax.set_title(f"#{bid}: protocol discharge capacity", fontsize=10)
        ax.set_xlabel("protocol cycle"); ax.set_ylabel("Q (Ah)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"v3_R5_capacity_traces.{ext}"), dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    order = ["fixed_1C", "fixed_2C", "fixed_3C", "arbitrary"]
    data = [df[df.group == g].D_adj.values for g in order]
    ax[0].boxplot(data, tick_labels=order)
    for i, d in enumerate(data, 1):
        ax[0].scatter(np.full(len(d), i) + np.random.normal(0, 0.05, len(d)),
                      d, s=14, color=GROUP_COL[order[i - 1]], zorder=3)
    ax[0].set_ylabel("D_adj (% of Q_ref per cycle)")
    ax[0].set_title("(a) Rate-adjusted fade by group")
    a = df[df.folder_type == "arb"]
    if pred is not None:
        ax[1].scatter(pred, a.D_adj, s=25, color=GROUP_COL["arbitrary"])
        lo = min(pred.min(), a.D_adj.min()); hi = max(pred.max(), a.D_adj.max())
        ax[1].plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1")
        ax[1].set_xlabel("predicted by linear superposition (%/cycle)")
        ax[1].set_ylabel("observed D_adj (%/cycle)")
        ax[1].set_title("(b) Arbitrary cells vs superposition prediction")
        ax[1].legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"v3_R6_fade_and_superposition.{ext}"),
                    dpi=300)
    plt.close(fig)


def main():
    sys.stdout = Tee(os.path.join(OUT_DIR, "v3_log.txt"))
    header("v3 CORRECTED EXTRACTION AND RE-ANALYSIS  (NEXRES-D-26-00964)")
    if not os.path.exists(CACHE):
        sys.exit(f"ERROR: {CACHE} not found. Run revision_diagnostics_G.py first.")
    with open(CACHE, "rb") as f:
        raw = pickle.load(f)
    df, series = extract(raw)
    df.to_csv(os.path.join(OUT_DIR, "v3_features.csv"), index=False)
    series.to_csv(os.path.join(OUT_DIR, "v3_protocol_cycles.csv"), index=False)
    pred = analyses(df, "D_adj")
    figures(df, series, pred)
    analyses(df, "D_log")
    header("DONE")
    print(f"  Outputs in {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()
