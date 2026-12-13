"""
revision_v4_1.py  (v4.1)
Path-dependence analysis, model benchmark and life metrics for the revised
manuscript NEXRES-D-26-00964 (Lu et al. LR1865SZ dataset).

Reads ./revision_outputs/raw_cache.pkl (made by revision_diagnostics_G.py).
Only the protocol workbook is used for fade; the slow first-20-cycle
workbook gives a reference capacity Q_ref.

SECTIONS
  0  Extraction. Exclusions: missing workbook, < 40 protocol cycles,
     Q_ref beyond 3 SD of its group type (relaxed from 2 SD; both reported).
  1  Fixed-cell fade laws. For each charge level k (1C, 2C, 3C) the relative
     retention R(n) = Q(n)/Q(first protocol cycle) of the fixed cells is
     fitted with a power law  1 - R = a_k * n^b_k.
     Variant "pooled" uses all discharge rates; variant "matched" uses only
     fixed cells with 3C discharge (as in the arbitrary group) where they
     exist.
  2  Superposition test on the arbitrary cells. Each cell's own charge-level
     sequence is integrated forward with the fixed-cell laws in two ways:
       Ah  : fade rate taken at the cell's total cycle count
             (throughput-based, Miner-type linear superposition)
       CAP : fade rate taken at the cycle count at which a fixed cell of
             that level would have the same remaining relative capacity
             (state-based; Karger et al. 2022)
     The comparison uses fractional capacity loss between the first and
     last cycle spent at the SAME charge level, so the unknown capacity
     offset between levels cancels and no scale parameter is fitted.
       basis "all levels": every level visited with a span >= MIN_SPAN
       basis "1C only"   : only 1C visits (lowest polarisation, closest to
                           true capacity)
     Residual = observed loss - predicted loss (percentage points).
     Negative residual = less fade than superposition predicts.
     Uncertainty: bootstrap over fixed cells (refit laws, repredict).
     Null calibration: the same machinery applied leave-one-cell-out to the
     fixed cells must give residuals near zero.
  3  Model benchmark (Reviewer 2): ridge regression, random forest, XGBoost (or sklearn
     gradient boosting if xgboost is absent), SVR, GP on identical folds:
     leave-one-cell-out, leave-one-group-out, and train-on-fixed /
     predict-arbitrary. Target: rate-adjusted fractional fade D_log.
  4  Life metrics: cycles to 80% retention (at the cycling rate) read from
     the MEASURED curves (mean curve and each cell); the power-law value is
     reported only as an extrapolation where 80% is not reached.
  5  (v4.1) Jackknife: drop each matched reference cell in turn and repeat
     the superposition test (a level left empty borrows its pooled cells).
  6  (v4.1) Manuscript figures Fig_A to Fig_D with full labels.

RUN:  python revision_v4_1.py
Outputs: revision_outputs/v41_* (log, CSVs) and Fig_A..Fig_D (PNG + PDF)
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
from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings("ignore")

OUT_DIR = "./revision_outputs"
CACHE = os.path.join(OUT_DIR, "raw_cache.pkl")
C1_AMPS = 2.4
MIN_PROTOCOL_CYCLES = 40
OUTLIER_SD = 3.0
MIN_SPAN = 10            # min cycles between first and last visit of a level
N_BOOT = 300
SEED = 42
rng_global = np.random.default_rng(SEED)

try:
    from xgboost import XGBRegressor
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False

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


def c_rate(lbl):
    try:
        return float(str(lbl).replace("C", ""))
    except ValueError:
        return np.nan


# =============================================================================
# 0. EXTRACTION
# =============================================================================

def per_cycle(df):
    rows = []
    for cyc, g in df.groupby("Cycle_Index"):
        I, cap = g["Current(A)"], g["Capacity(Ah)"]
        ch, dis = I > 0.05, I < -0.05
        r = {"cycle": int(cyc)}
        if ch.sum() > 2:
            r["cc_charge_A"] = float(np.median(I[ch]))
        if dis.sum() > 2:
            r["Qdis"] = float(cap[dis].max() - cap[dis].min())
        rows.append(r)
    return pd.DataFrame(rows)


def extract(raw):
    feats, series = [], []
    for bid, r in sorted(raw.items()):
        meta = v2.BATTERY_META.get(bid)
        if meta is None or r.get("cycles") is None or r.get("first20") is None:
            print(f"  #{bid}: missing a workbook, excluded")
            continue
        chg, dis, _, ftype = meta
        ref = per_cycle(r["first20"]).dropna(subset=["Qdis"])
        Q_ref = ref[ref.cycle.between(2, 6)].Qdis.mean()
        s = per_cycle(r["cycles"]).dropna(subset=["Qdis", "cc_charge_A"])
        s = s[(s.cycle >= 2) & (s.Qdis > 0.05)].copy()
        if len(s) < MIN_PROTOCOL_CYCLES:
            print(f"  #{bid}: {len(s)} protocol cycles, excluded")
            continue
        s["level"] = np.clip(np.round(s.cc_charge_A / C1_AMPS), 1, 3).astype(int)
        s["battery_id"] = bid
        lv = s.level.values
        # rate-adjusted fractional fade: ln Q on cycle + level dummies
        X = pd.concat([s[["cycle"]].astype(float),
                       pd.get_dummies(s.level, drop_first=True, dtype=float)], axis=1)
        D_log = -LinearRegression().fit(X.values, np.log(s.Qdis.values)).coef_[0] * 100
        feats.append(dict(
            battery_id=bid, folder_type=ftype,
            group="arbitrary" if ftype == "arb" else f"fixed_{chg}",
            charge_C=c_rate(chg) if ftype != "arb" else np.nan,
            discharge_C=c_rate(dis), Q_ref=Q_ref,
            mu_rate=s.cc_charge_A.mean(), sigma_rate=s.cc_charge_A.std(),
            n_switch=int((np.diff(lv) != 0).sum()),
            frac_1C=(lv == 1).mean(), frac_2C=(lv == 2).mean(),
            frac_3C=(lv == 3).mean(), D_log=D_log, n_cycles=len(s)))
        series.append(s)
    df = pd.DataFrame(feats)
    series = pd.concat(series, ignore_index=True)

    keep = []
    for ft, g in df.groupby("folder_type"):
        sd = g.Q_ref.std()
        z = (g.Q_ref - g.Q_ref.mean()) / sd if sd > 0 else g.Q_ref * 0.0
        out2 = g[z.abs() > 2].battery_id.tolist()
        out3 = g[z.abs() > OUTLIER_SD].battery_id.tolist()
        print(f"  [{ft}] Q_ref beyond 2 SD (old rule): {out2} | "
              f"beyond {OUTLIER_SD:.0f} SD (applied): {out3}")
        keep.append(g[z.abs() <= OUTLIER_SD])
    df = pd.concat(keep).sort_values("battery_id").reset_index(drop=True)
    series = series[series.battery_id.isin(df.battery_id)]
    return df, series


# =============================================================================
# 1. FIXED-CELL FADE LAWS   1 - R = a n^b
# =============================================================================

def law(n, a, b):
    return a * np.power(np.maximum(n, 1e-9), b)


def fixed_curves(df, series, ids):
    """Return {level: DataFrame of (n, R)} for the given fixed cell ids."""
    out = {}
    for bid in ids:
        s = series[series.battery_id == bid].sort_values("cycle")
        if s.empty:
            continue
        k = int(s.level.mode().iloc[0])
        n = (s.cycle - s.cycle.iloc[0]).values.astype(float)
        R = s.Qdis.values / s.Qdis.values[:3].mean()
        out.setdefault(k, []).append(pd.DataFrame({"n": n, "R": R, "bid": bid}))
    return {k: pd.concat(v) for k, v in out.items()}


def fit_laws(curves):
    laws = {}
    for k, d in curves.items():
        d = d[d.n > 0]
        try:
            p, _ = curve_fit(law, d.n.values, 1 - d.R.values, p0=[0.005, 1.0],
                             bounds=([1e-8, 0.2], [5.0, 3.0]), maxfev=20000)
        except Exception:
            p = np.array([np.nan, np.nan])
        laws[k] = p
    return laws


def fill_missing_levels(laws):
    """If a level has no law (e.g. 3C matched set empty) borrow nearest."""
    for k in (1, 2, 3):
        if k not in laws or np.isnan(laws[k]).any():
            cand = [j for j in laws if not np.isnan(laws[j]).any()]
            if cand:
                laws[k] = laws[min(cand, key=lambda j: abs(j - k))]
    return laws


# =============================================================================
# 2. FORWARD INTEGRATION AND SUPERPOSITION TEST
# =============================================================================

class PowerRef:
    """F(n) = a n^b, exact cycle-to-cycle increments."""
    def __init__(self, a, b):
        self.a, self.b = a, b
    def F(self, n):
        return self.a * max(n, 0.0) ** self.b
    def dF(self, n):
        return self.F(n + 1) - self.F(n)
    def age(self, F):
        return (max(F, 0.0) / self.a) ** (1.0 / self.b)


class EmpiricalRef:
    """Mean measured fade curve of the fixed cells at one charge level,
    made non-decreasing; linear extrapolation beyond the last cycle."""
    def __init__(self, d):
        d = d.assign(n=d.n.round().astype(int))
        m = d.groupby("n").R.mean().sort_index()
        self.n = m.index.values.astype(float)
        F = pd.Series(np.clip(1.0 - m.values, 0.0, None)).rolling(
            5, center=True, min_periods=1).mean().to_numpy(copy=True)  # light smoothing
        F[0] = 0.0
        # strictly increasing (tiny ramp) so the state-based age is unique
        self.Fc = np.maximum.accumulate(F) + 1e-5 * (self.n - self.n[0])
        tail = min(10, len(self.n) - 1)
        self.slope = max((self.Fc[-1] - self.Fc[-1 - tail]) /
                         (self.n[-1] - self.n[-1 - tail]), 1e-6)
    def F(self, n):
        if n <= self.n[-1]:
            return float(np.interp(n, self.n, self.Fc))
        return float(self.Fc[-1] + self.slope * (n - self.n[-1]))
    def dF(self, n):
        return self.F(n + 1) - self.F(n)
    def age(self, F):
        if F <= self.Fc[-1]:
            # first age at which the (monotone) curve reaches F
            return float(np.interp(F, self.Fc, self.n))
        return float(self.n[-1] + (F - self.Fc[-1]) / self.slope)


def build_refs(curves, kind):
    refs = {}
    if kind == "power":
        for k, p in fit_laws(curves).items():
            if not np.isnan(p).any():
                refs[k] = PowerRef(*p)
    else:
        for k, d in curves.items():
            refs[k] = EmpiricalRef(d)
    for k in (1, 2, 3):                        # borrow nearest level if missing
        if k not in refs and refs:
            refs[k] = refs[min(refs, key=lambda j: abs(j - k))]
    return refs


def simulate(levels, refs, method):
    """Relative state R over a level sequence (one entry per cycle).
    Ah : fade increment taken at the cell's total cycle count (Miner-type)
    CAP: fade increment taken at the age where the reference curve has the
         cell's current fade (state-based)."""
    R = np.empty(len(levels))
    R[0] = 1.0
    for i in range(1, len(levels)):
        ref = refs[int(levels[i])]
        n_eq = (i - 1) if method == "Ah" else ref.age(max(1.0 - R[i - 1], 0.0))
        R[i] = R[i - 1] - ref.dF(n_eq)
    return np.maximum(R, 1e-3)


def level_losses(s, R_pred, only_level=None):
    """Observed and predicted fractional loss between first and last visit
    of each level; returns list of (level, span, obs_pct, pred_pct)."""
    s = s.reset_index(drop=True)
    out = []
    for k, g in s.groupby("level"):
        if only_level is not None and k != only_level:
            continue
        i0, i1 = g.index.min(), g.index.max()
        if g.cycle.loc[i1] - g.cycle.loc[i0] < MIN_SPAN:
            continue
        q0 = s.Qdis.loc[i0:i0 + 1][s.level.loc[i0:i0 + 1] == k].mean()
        q1 = s.Qdis.loc[i1 - 1:i1][s.level.loc[i1 - 1:i1] == k].mean()
        obs = (1 - q1 / q0) * 100
        pred = (1 - R_pred[i1] / R_pred[i0]) * 100
        out.append((k, int(g.cycle.loc[i1] - g.cycle.loc[i0]), obs, pred))
    return out


def superposition(df, series, refs, label):
    rows = []
    for bid in df[df.folder_type == "arb"].battery_id:
        s = series[series.battery_id == bid].sort_values("cycle").reset_index(drop=True)
        for method in ("Ah", "CAP"):
            Rp = simulate(s.level.values, refs, method)
            for basis, only in (("all levels", None), ("1C only", 1)):
                ll = level_losses(s, Rp, only)
                if not ll:
                    continue
                span = np.array([x[1] for x in ll], float)
                obs = np.average([x[2] for x in ll], weights=span)
                pred = np.average([x[3] for x in ll], weights=span)
                rows.append(dict(battery_id=bid, method=method, basis=basis,
                                 obs=obs, pred=pred, resid=obs - pred))
    res = pd.DataFrame(rows).merge(df[["battery_id", "n_switch", "frac_1C",
                                       "mu_rate", "sigma_rate"]], on="battery_id")
    print(f"\n  Law set: {label}")
    for (m, b), g in res.groupby(["method", "basis"]):
        t, p = stats.ttest_1samp(g.resid, 0.0)
        try:
            _, pw = stats.wilcoxon(g.resid)
        except ValueError:
            pw = np.nan
        r, pr = stats.pearsonr(g.n_switch, g.resid) if len(g) > 3 else (np.nan, np.nan)
        rel = (g.resid.abs() / g.obs.abs().clip(lower=1e-6)).median() * 100
        print(f"    {m:3s} | {b:10s} | n={len(g):2d} | obs {g.obs.mean():6.2f} pp, "
              f"pred {g.pred.mean():6.2f} pp | resid {g.resid.mean():6.2f} "
              f"(SD {g.resid.std():5.2f}), t p={p:.3g}, Wilcoxon p={pw:.3g} | "
              f"median |rel err| {rel:5.1f}% | r(resid, n_switch)={r:5.2f} (p={pr:.3g})")
    res["law_set"] = label
    return res


def null_calibration(df, series, kind):
    """Leave-one-cell-out on fixed cells: refit laws without the cell,
    predict its loss over its whole life. Residuals should be ~0."""
    fx = df[df.folder_type == "fixed"]
    rows = []
    for bid in fx.battery_id:
        others = [b for b in fx.battery_id if b != bid]
        refs = build_refs(fixed_curves(df, series, others), kind)
        s = series[series.battery_id == bid].sort_values("cycle").reset_index(drop=True)
        for method in ("Ah", "CAP"):
            Rp = simulate(s.level.values, refs, method)
            ll = level_losses(s, Rp)
            if ll:
                rows.append(dict(battery_id=bid, method=method,
                                 obs=ll[0][2], pred=ll[0][3], resid=ll[0][2] - ll[0][3]))
    res = pd.DataFrame(rows)
    for m, g in res.groupby("method"):
        print(f"    {m:3s}: fixed-cell LOCO resid mean {g.resid.mean():6.2f} pp "
              f"(SD {g.resid.std():5.2f}, n={len(g)})")
    return res


def bootstrap(df, series, base_ids_by_level, kind):
    """Bootstrap fixed cells within level; return CI of mean residual."""
    arb = df[df.folder_type == "arb"].battery_id.tolist()
    seqs = {b: series[series.battery_id == b].sort_values("cycle").reset_index(drop=True)
            for b in arb}
    store, out = {}, {}
    rng = np.random.default_rng(SEED)
    for it in range(N_BOOT):
        ids = []
        for k, lst in base_ids_by_level.items():
            ids += list(rng.choice(lst, size=len(lst), replace=True))
        refs = build_refs(fixed_curves(df, series, ids), kind)
        for method in ("Ah", "CAP"):
            for basis, only in (("all levels", None), ("1C only", 1)):
                vals = []
                for b, s in seqs.items():
                    ll = level_losses(s, simulate(s.level.values, refs, method), only)
                    if ll:
                        w = np.array([x[1] for x in ll], float)
                        vals.append(np.average([x[2] - x[3] for x in ll], weights=w))
                store.setdefault((method, basis), []).append(np.mean(vals))
    for key, v in store.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        print(f"    {key[0]:3s} | {key[1]:10s}: mean resid 95% bootstrap CI "
              f"[{lo:6.2f}, {hi:6.2f}] pp")
        out[key] = (lo, hi)
    return out


# =============================================================================
# 3. MODEL BENCHMARK
# =============================================================================

def models():
    m = {
        "Ridge (linear)": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
        "RandomForest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                              random_state=SEED),
        "SVR": make_pipeline(StandardScaler(), SVR(C=1.0, epsilon=0.02)),
        "GP": make_pipeline(StandardScaler(), GaussianProcessRegressor(
            kernel=C(1.0) * RBF(1.0) + WhiteKernel(0.1),
            normalize_y=True, n_restarts_optimizer=3, random_state=SEED)),
    }
    if HAVE_XGB:
        m["XGBoost"] = XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.05,
                                    subsample=0.8, random_state=SEED, verbosity=0)
    else:
        m["GradBoost (sklearn)"] = GradientBoostingRegressor(
            n_estimators=300, max_depth=2, learning_rate=0.05, random_state=SEED)
    return m


def benchmark(df):
    feats = ["mu_rate", "sigma_rate", "n_switch", "discharge_C"]
    X, y = df[feats].values.astype(float), df.D_log.values
    groups = df.group.values
    rows = []
    schemes = {"leave-one-cell-out": [(np.delete(np.arange(len(y)), i), [i])
                                      for i in range(len(y))],
               "leave-one-group-out": [(np.where(groups != g)[0], np.where(groups == g)[0])
                                       for g in np.unique(groups)],
               "train fixed -> predict arbitrary": [(
                   np.where(df.folder_type == "fixed")[0],
                   np.where(df.folder_type == "arb")[0])]}
    for sname, splits in schemes.items():
        for mname, mdl in models().items():
            pred = np.full(len(y), np.nan)
            for tr, te in splits:
                # drop features that are (near) constant in the training cells,
                # e.g. sigma_rate and n_switch when training on fixed cells only
                keep = X[tr].std(axis=0) > 0.05 * (X.std(axis=0) + 1e-12)
                try:
                    mdl.fit(X[tr][:, keep], y[tr])
                    pred[te] = mdl.predict(X[te][:, keep])
                except Exception:
                    pass
            ok = np.isfinite(pred)
            r2 = r2_score(y[ok], pred[ok]); rmse = np.sqrt(mean_squared_error(y[ok], pred[ok]))
            rows.append(dict(scheme=sname, model=mname, R2=r2, RMSE=rmse, n=int(ok.sum())))
            print(f"  {sname:32s} | {mname:20s} | R2 = {r2:8.3f} | RMSE = {rmse:.4f} %/cycle")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, "v41_model_benchmark.csv"), index=False)
    print("  Note: in 'train fixed -> predict arbitrary' the fixed cells have zero")
    print("  sigma_rate and n_switch, so no model can learn those effects; this")
    print("  scheme tests extrapolation from mean rate alone.")
    # permutation importance-free summary: RF impurity importance (full data)
    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=SEED).fit(X, y)
    print("  RandomForest feature importance (full data): " +
          ", ".join(f"{f} {v:.2f}" for f, v in zip(feats, rf.feature_importances_)))
    print("  Caution: sigma_rate is ~0 for every fixed cell and > 1.4 A for every")
    print("  arbitrary cell, so its importance largely encodes group membership.")
    return res


# =============================================================================
# 4. LIFE METRICS
# =============================================================================

def crossing(n, R, level=0.8):
    """First cycle where R falls to <= level (linear interpolation)."""
    below = np.where(R <= level)[0]
    if len(below) == 0:
        return np.nan
    j = below[0]
    if j == 0:
        return float(n[0])
    return float(n[j - 1] + (R[j - 1] - level) / (R[j - 1] - R[j]) * (n[j] - n[j - 1]))


def life_metrics(df, series, ids_by_level):
    rows = []
    for k, ids in sorted(ids_by_level.items()):
        curves = fixed_curves(df, series, ids)[k]
        per_cell = [crossing(g.n.values, g.R.values) for _, g in curves.groupby("bid")]
        per_cell = np.array(per_cell, float)
        ref = EmpiricalRef(curves)
        n_mean = crossing(ref.n, 1 - ref.Fc)
        reached = np.isfinite(per_cell).sum()
        a, b = fit_laws({k: curves})[k]
        n_pow = (0.2 / a) ** (1 / b) if np.isfinite(a) else np.nan
        last = curves.groupby("bid").R.last().mean() * 100
        if reached:
            pc = per_cell[np.isfinite(per_cell)]
            txt = (f"mean curve {n_mean:5.1f} cycles; cells: median {np.median(pc):5.1f} "
                   f"(range {pc.min():.1f} to {pc.max():.1f}), {reached}/{len(ids)} reached 80%")
        else:
            txt = (f"80% NOT reached in {int(curves.n.max())} cycles (retention at end "
                   f"{last:.1f}%); power-law extrapolation {n_pow:.0f} cycles, "
                   f"indicative only")
        print(f"  {k}C charge: {txt}")
        rows.append(dict(level=f"{k}C", n_cells=len(ids), mean_curve_n80=n_mean,
                         cells_reached=int(reached),
                         cell_median_n80=np.nanmedian(per_cell) if reached else np.nan,
                         cell_min_n80=np.nanmin(per_cell) if reached else np.nan,
                         cell_max_n80=np.nanmax(per_cell) if reached else np.nan,
                         end_retention_pct=last, powerlaw_extrapolated_n80=n_pow))
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "v41_life_metrics.csv"), index=False)


def mean_resid(df, series, refs, method, only):
    vals = []
    for bid in df[df.folder_type == "arb"].battery_id:
        s = series[series.battery_id == bid].sort_values("cycle").reset_index(drop=True)
        ll = level_losses(s, simulate(s.level.values, refs, method), only)
        if ll:
            w = np.array([x[1] for x in ll], float)
            vals.append(np.average([x[2] - x[3] for x in ll], weights=w))
    return float(np.mean(vals))


def jackknife(df, series, ids_matched, ids_pooled):
    rows = []
    cells = sorted(sum(ids_matched.values(), []))
    for drop in [None] + cells:
        ids, note = {}, []
        for k, lst in ids_matched.items():
            keep = [c for c in lst if c != drop]
            if not keep:
                keep = [c for c in ids_pooled[k] if c != drop]
                note.append(f"{k}C borrows pooled {keep}")
            ids[k] = keep
        refs = build_refs(fixed_curves(df, series, sum(ids.values(), [])), "empirical")
        r = dict(dropped="none" if drop is None else f"#{drop}", note="; ".join(note))
        for m in ("Ah", "CAP"):
            for basis, only in (("all", None), ("1C", 1)):
                r[f"{m}_{basis}"] = mean_resid(df, series, refs, m, only)
        rows.append(r)
        print(f"  drop {r['dropped']:>5s} | Ah all {r['Ah_all']:6.2f} | Ah 1C {r['Ah_1C']:6.2f} | "
              f"CAP all {r['CAP_all']:6.2f} | CAP 1C {r['CAP_1C']:6.2f} pp  {r['note']}")
    jk = pd.DataFrame(rows)
    jk.to_csv(os.path.join(OUT_DIR, "v41_jackknife.csv"), index=False)
    return jk


# =============================================================================
# FIGURES
# =============================================================================

LC = {1: "#2CA02C", 2: "#F7B731", 3: "#D62728"}


def figures(df, series, laws, sup):
    curves = fixed_curves(df, series, df[df.folder_type == "fixed"].battery_id)
    fig, ax = plt.subplots(figsize=(7, 5))
    for k, d in curves.items():
        for _, g in d.groupby("bid"):
            ax.plot(g.n, g.R * 100, color=LC[k], alpha=0.35, lw=1)
        n = np.linspace(0, 100, 200)
        ax.plot(n, (1 - law(n, *laws[k])) * 100, color=LC[k], lw=2.5,
                label=f"{k}C fit: 1-R = {laws[k][0]:.3g} n^{laws[k][1]:.2f}")
    ax.set_xlabel("protocol cycle"); ax.set_ylabel("retention at cycling rate (%)")
    ax.set_title("R7. Fixed-rate fade laws"); ax.legend(fontsize=8)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"v41_R7_fixed_laws.{e}"), dpi=300)
    plt.close(fig)

    s = sup[(sup.law_set == "empirical/matched")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, m, col in zip(axes[:2], ("Ah", "CAP"), ("#7F7F7F", "#3A7DC9")):
        for basis, mk in (("all levels", "o"), ("1C only", "^")):
            g = s[(s.method == m) & (s.basis == basis)]
            ax.scatter(g.pred, g.obs, marker=mk, s=28, alpha=0.8, color=col, label=basis)
        lim = [min(s.pred.min(), s.obs.min()) - 1, max(s.pred.max(), s.obs.max()) + 1]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlabel("predicted loss (pp)"); ax.set_ylabel("observed loss (pp)")
        ax.set_title(f"R8. {m} superposition (empirical, matched)"); ax.legend(fontsize=8)
    g = s[(s.method == "CAP") & (s.basis == "all levels")]
    axes[2].scatter(g.n_switch, g.resid, color="#3A7DC9", s=28)
    axes[2].axhline(0, color="k", lw=1)
    axes[2].set_xlabel("number of charge-rate switches")
    axes[2].set_ylabel("residual, observed - CAP predicted (pp)")
    axes[2].set_title("R9. Residual vs switching")
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"v41_R8_R9_superposition.{e}"), dpi=300)
    plt.close(fig)


def manuscript_figures(df, series, sup, cis, bench, ids_pooled):
    plt.rcParams.update({"font.size": 10})
    names = {1: "1C charge", 2: "2C charge", 3: "3C charge"}

    # Fig A: fixed-cell retention curves and the mean reference curves
    curves = fixed_curves(df, series, sum(ids_pooled.values(), []))
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for k, d in sorted(curves.items()):
        for _, g in d.groupby("bid"):
            ax.plot(g.n, g.R * 100, color=LC[k], alpha=0.3, lw=0.9)
        ref = EmpiricalRef(d)
        ax.plot(ref.n, (1 - ref.Fc) * 100, color=LC[k], lw=2.4,
                label=f"{names[k]} (n = {d.bid.nunique()} cells, mean)")
    ax.axhline(80, color="grey", ls=":", lw=1)
    ax.text(1, 81.5, "80% retention", color="grey", fontsize=8)
    ax.set_xlabel("Protocol cycle number")
    ax.set_ylabel("Discharge capacity retention at the cycling rate (%)")
    ax.set_title("Fixed-rate cells: capacity retention by charge rate")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"Fig_A_fixed_rate_retention.{e}"), dpi=300)
    plt.close(fig)

    # Fig B: observed vs predicted loss, matched empirical references
    s = sup[sup.law_set == "empirical/matched"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    titles = {"Ah": "Cycle-based (Miner-type) superposition",
              "CAP": "Capacity-based (state) superposition"}
    for ax, m in zip(axes, ("Ah", "CAP")):
        for basis, mk, lab in (("all levels", "o", "all charge rates"),
                               ("1C only", "^", "1C blocks only")):
            g = s[(s.method == m) & (s.basis == basis)]
            lo, hi = cis.get((m, basis), (np.nan, np.nan))
            ax.scatter(g.pred, g.obs, marker=mk, s=26, alpha=0.75,
                       label=f"{lab}: mean residual {g.resid.mean():.1f} pp "
                             f"[{lo:.1f}, {hi:.1f}]")
        lim = [0, max(s.pred.max(), s.obs.max()) + 5]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("Predicted capacity loss from fixed-rate cells (pp)")
        ax.set_title(titles[m], fontsize=10)
        ax.legend(fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("Observed capacity loss, random-rate cells (pp)")
    fig.suptitle("Random-rate cells vs superposition of fixed-rate fade "
                 "(3C-discharge references; 95% bootstrap CI)", fontsize=10)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"Fig_B_superposition.{e}"), dpi=300)
    plt.close(fig)

    # Fig C: two capacity bases (legend below the axes, values on bars)
    sty = {"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
           "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
           "axes.spines.right": False, "axes.titlelocation": "left"}
    with plt.rc_context(sty):
        fig, ax = plt.subplots(figsize=(3.5, 3.0))
        bases = (("all levels", "At cycling rate"), ("1C only", "In 1C blocks"))
        obs = [s[(s.method == "Ah") & (s.basis == b)].obs.mean() for b, _ in bases]
        pa = [s[(s.method == "Ah") & (s.basis == b)].pred.mean() for b, _ in bases]
        pc = [s[(s.method == "CAP") & (s.basis == b)].pred.mean() for b, _ in bases]
        x = np.arange(2); w = 0.26
        for off, vals, col, lab in ((-w, obs, "#2b6cb0", "Observed"),
                                    (0, pa, "#7f7f7f", "Predicted, cycle-based"),
                                    (w, pc, "#c75b12", "Predicted, capacity-based")):
            bars = ax.bar(x + off, vals, w, color=col, label=lab)
            for b_, v in zip(bars, vals):
                ax.text(b_.get_x() + b_.get_width() / 2, v + 0.8, f"{v:.0f}",
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in bases])
        ax.set_xlabel("Basis on which capacity is measured")
        ax.set_ylabel("Mean capacity loss, random-rate cells (pp)")
        ax.set_ylim(0, max(pc) * 1.17)
        ax.set_title("Cycle-based superposition matches at\nthe cycling rate")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1, frameon=False)
        fig.savefig(os.path.join(OUT_DIR, "Fig_C_measurement_basis.png"), dpi=400, bbox_inches="tight")
        plt.close(fig)

    # Fig D: model benchmark (bars below R2 = -1 cut, hatched, true value printed)
    with plt.rc_context(sty):
        schemes = list(dict.fromkeys(bench.scheme))
        models_ = list(dict.fromkeys(bench.model))
        slab = {"leave-one-cell-out": "Leave one\ncell out",
                "leave-one-group-out": "Leave one\ngroup out",
                "train fixed -> predict arbitrary": "Train fixed,\npredict random"}
        mlab = {"Ridge (linear)": "Ridge (linear)", "RandomForest": "Random forest",
                "SVR": "SVR", "GP": "Gaussian process", "XGBoost": "XGBoost"}
        mcol = {"Ridge (linear)": "#2b6cb0", "RandomForest": "#6b8e23", "SVR": "#8e6bb0",
                "GP": "#c75b12", "XGBoost": "#b0a36b"}
        FLOOR = -1.0
        fig, ax = plt.subplots(figsize=(7.2, 3.2)); w = 0.8 / len(models_)
        for i, mname in enumerate(models_):
            for j, sc in enumerate(schemes):
                v = bench[(bench.scheme == sc) & (bench.model == mname)].R2.iloc[0]
                xx = j + i * w - 0.4 + w / 2; cut = v < FLOOR
                ax.bar(xx, max(v, FLOOR), w, color=mcol.get(mname, "0.5"),
                       hatch="///" if cut else None, edgecolor="white" if cut else None,
                       lw=0, label=mlab.get(mname, mname) if j == 0 else None)
                if cut:
                    ax.text(xx, FLOOR - 0.04, f"{v:.1f}", ha="center", va="top", fontsize=7)
                elif j == 0:
                    ax.text(xx, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.axhline(0, color="0.2", lw=0.8)
        ax.set_xticks(range(len(schemes)))
        ax.set_xticklabels([slab.get(s_, s_) for s_ in schemes], fontsize=8)
        ax.set_ylim(-1.25, 1.05); ax.set_ylabel("Cross-validated R$^2$")
        ax.set_title("Flexible models fit within groups but fail to transfer across operating conditions")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
        ax.text(1.02, 0.18, "Hatched bars are\ncut at R$^2$ = $-$1;\nthe true value is\nprinted below",
                transform=ax.transAxes, fontsize=7, color="0.35", va="top")
        ax.text(0.02, 0.04, "↑ higher = better", transform=ax.transAxes, fontsize=8, color="0.45")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "Fig_D_model_benchmark.png"), dpi=400, bbox_inches="tight")
        plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

def main():
    sys.stdout = Tee(os.path.join(OUT_DIR, "v41_log.txt"))
    header("v4.1 PATH-DEPENDENCE ANALYSIS  (NEXRES-D-26-00964)")
    if not os.path.exists(CACHE):
        sys.exit(f"ERROR: {CACHE} not found. Run revision_diagnostics_G.py first.")
    with open(CACHE, "rb") as f:
        raw = pickle.load(f)

    header("0. EXTRACTION")
    df, series = extract(raw)
    df.to_csv(os.path.join(OUT_DIR, "v41_features.csv"), index=False)
    print(f"\n  Cells analysed: {len(df)} | " +
          ", ".join(f"{g}: {n}" for g, n in df.group.value_counts().items()))

    fx = df[df.folder_type == "fixed"]
    ids_pooled = {int(k): g.battery_id.tolist() for k, g in fx.groupby("charge_C")}
    ids_matched = {int(k): g[g.discharge_C == 3].battery_id.tolist()
                   for k, g in fx.groupby("charge_C")}
    ids_matched = {k: v for k, v in ids_matched.items() if v}
    for k in ids_pooled:                       # no 3C-discharge cells at this level
        ids_matched.setdefault(k, ids_pooled[k])

    header("1. FIXED-CELL FADE LAWS  (1 - R = a n^b, R at the cycling rate)")
    laws_p = fill_missing_levels(fit_laws(fixed_curves(df, series,
                                 sum(ids_pooled.values(), []))))
    laws_m = fill_missing_levels(fit_laws(fixed_curves(df, series,
                                 sum(ids_matched.values(), []))))
    for name, L, ids in (("pooled", laws_p, ids_pooled), ("matched", laws_m, ids_matched)):
        for k in (1, 2, 3):
            print(f"  {name:7s} | {k}C: a = {L[k][0]:.4g}, b = {L[k][1]:.3f} "
                  f"| cells {ids.get(k, [])}")

    header("2. SUPERPOSITION TEST ON ARBITRARY CELLS")
    curves_p = fixed_curves(df, series, sum(ids_pooled.values(), []))
    curves_m = fixed_curves(df, series, sum(ids_matched.values(), []))
    sups = []
    for kind in ("empirical", "power"):
        tag = "PRIMARY" if kind == "empirical" else "sensitivity"
        print(f"\n  ---- Reference curves: {kind} ({tag}) ----")
        print("  Null calibration (fixed cells, leave-one-cell-out, pooled):")
        null_calibration(df, series, kind)
        sups.append(superposition(df, series, build_refs(curves_p, kind), f"{kind}/pooled"))
        sups.append(superposition(df, series, build_refs(curves_m, kind), f"{kind}/matched"))
    sup = pd.concat(sups)
    sup.to_csv(os.path.join(OUT_DIR, "v41_superposition.csv"), index=False)
    cis = {}
    for nm, ids in (("pooled", ids_pooled), ("matched", ids_matched)):
        print(f"\n  Bootstrap over fixed cells ({N_BOOT} resamples, empirical/{nm}):")
        ci = bootstrap(df, series, ids, "empirical")
        if nm == "matched":
            cis = ci

    header("2b. JACKKNIFE: DROP EACH MATCHED REFERENCE CELL (empirical curves)")
    jackknife(df, series, ids_matched, ids_pooled)

    header("3. MODEL BENCHMARK  (target: D_log, rate-adjusted % fade per cycle)")
    if not HAVE_XGB:
        print("  xgboost not installed (pip install xgboost); using sklearn "
              "GradientBoostingRegressor instead.")
    bench = benchmark(df)

    header("4. LIFE METRICS  (cycles to 80% retention at the cycling rate, measured curves)")
    life_metrics(df, series, ids_pooled)

    figures(df, series, laws_p, sup)
    manuscript_figures(df, series, sup, cis, bench, ids_pooled)
    header("DONE")
    print(f"  Outputs in {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()
