"""
=============================================================================
revision_analysis.py
Major-revision analyses for:
  "Beyond Mean Charge Rate: Current Variability as the Dominant Predictor
   of Battery Capacity Fade"  (Next Research, NEXRES-D-26-00964)

Reuses the data loading and feature extraction of
battery_analysis_pipeline_v2.py, so every feature (Q0, D, mu(Ic), sigma(Ic))
is computed exactly as in the submitted manuscript.

WHAT THIS SCRIPT ADDS
  A. Feature table         : per-battery features saved to CSV
  B. Fair predictor test   : LOO-CV for mu alone, sigma alone, mu + sigma,
                             using the same models for every predictor
                             (OLS, the v2 physics-informed GP, ARD GP)
  C. Partial correlations  : sigma | mu  and  mu | sigma
  D. Group-held-out test   : leave-one-group-out CV (groups: arbitrary,
                             fixed 1C, fixed 2C, fixed 3C charge)
  E. Within-arbitrary test : correlations and LOO-CV inside the 54
                             arbitrary cells only (no fixed-group clusters)
  F. Cubic law check       : LOO-CV and leave-one-group-out of the cubic,
                             plus bootstrap 95% CIs of its parameters
  G. Raw-data diagnostics  : (needs the dataset)
       G1  Cycle_Index range of each Excel file, and overlap between the
           first-20-cycle file and the remaining-cycles file
       G2  per-cycle mean charge current vs cycle for example cells,
           to explain why "fixed" cells show a large sigma(Ic)
       G3  sigma(Ic) and D recomputed from cycles 21+ only
       G4  alternative discharge capacity (max - min of the Capacity
           register during discharge) and implied nominal capacity

HOW TO RUN
  1. Put this file in the same folder as battery_analysis_pipeline_v2.py
  2. Set DATASET_ROOT below
  3. python revision_analysis.py
  Everything is written to ./revision_outputs/ :
     revision_log.txt, battery_features.csv, file_cycle_ranges.csv,
     per_cycle_examples.csv, and figures R1 to R4 (PNG + PDF, 300 DPI)

  Optional:  python revision_analysis.py --from-log v2_run_log.txt
     runs sections B to F from the per-battery lines of a v2 console log
     (no dataset needed; skips section G).
=============================================================================
"""

import os
import sys
import re
import glob
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (RBF, WhiteKernel,
                                              ConstantKernel as C)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

# =============================================================================
# USER CONFIGURATION
# =============================================================================

DATASET_ROOT = r"C:\BatteryStrorage\BatteryDataSet"   # <- SET YOUR PATH HERE
OUT_DIR      = "./revision_outputs"
SEED         = 42
N_BOOT       = 2000            # bootstrap resamples for cubic parameter CIs
GP_RESTARTS  = 4               # same as the v2 LOO folds

# Example cells for the raw-data diagnostics (G2)
EXAMPLE_CELLS = {44: "fixed 1C", 32: "fixed 2C", 6: "fixed 3C", 1: "arbitrary"}

np.random.seed(SEED)
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# LOGGING: print to screen and to revision_log.txt
# =============================================================================

class Tee:
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def header(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


# =============================================================================
# DATA: from the dataset (via v2) or from a v2 console log
# =============================================================================

def load_from_dataset(root):
    """Run the v2 Stage 1 loader and return (all_results, df)."""
    try:
        import battery_analysis_pipeline_v2 as v2
    except ImportError:
        sys.exit("ERROR: battery_analysis_pipeline_v2.py must be in the "
                 "same folder as this script.")
    v2.DATASET_ROOT = root
    all_results, df = v2.load_all_batteries(root)
    return v2, all_results, df


LOG_LINE = re.compile(
    r"Battery\s*#\s*(\d+)\s*\[(\w+)\s*\]\s*Q0=([\d.]+)Ah\s+D=([-\d.]+)%/cyc\s+"
    r"μ\(Ic\)=([\d.]+)A\s+σ\(Ic\)=([\d.]+)A\s+ν=([\d.]+)\s+n=(\d+)")


def load_from_log(path):
    """Rebuild the per-battery table from a v2 console log."""
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = LOG_LINE.search(line)
            if m:
                bid, ft, q0, d, mu, sd, nu, n = m.groups()
                rows.append(dict(battery_id=int(bid), folder_type=ft,
                                 Q0=float(q0), degradation_rate=float(d),
                                 mean_charge_A=float(mu),
                                 std_charge_A=float(sd),
                                 variability_index=float(nu),
                                 n_cycles=int(n)))
    df = pd.DataFrame(rows).drop_duplicates("battery_id")
    # Same pre-specified Q0 exclusion as v2 (> 2 SD from group mean)
    keep = []
    for ft, g in df.groupby("folder_type"):
        lo, hi = g.Q0.mean() - 2 * g.Q0.std(), g.Q0.mean() + 2 * g.Q0.std()
        out = g[~g.Q0.between(lo, hi)].battery_id.tolist()
        if out:
            print(f"  Q0 outliers excluded [{ft}]: {out}")
        keep.append(g[g.Q0.between(lo, hi)])
    return pd.concat(keep).sort_values("battery_id").reset_index(drop=True)


def add_groups(df):
    """Group label: arbitrary / fixed by nominal charge C-rate."""
    charge_label = {44: "1C", 48: "1C", 52: "1C", 57: "1C",
                    19: "2C", 41: "2C", 58: "2C", 32: "2C", 35: "2C",
                    38: "2C", 45: "2C", 49: "2C", 53: "2C",
                    2: "3C", 6: "3C", 10: "3C", 13: "3C", 16: "3C",
                    23: "3C", 22: "3C", 26: "3C", 29: "3C"}
    def g(r):
        if r.folder_type == "arb":
            return "arbitrary"
        return "fixed_" + charge_label.get(int(r.battery_id), "?")
    df = df.copy()
    df["group"] = df.apply(g, axis=1)
    return df


# =============================================================================
# MODELS (identical treatment for every predictor set)
# =============================================================================

def make_v2_gp(v2_module):
    """Return a factory for the v2 physics-informed GP (1-D input only)."""
    if v2_module is None:
        return None
    class _Quiet:
        def write(self, *a): pass
        def flush(self): pass
    def fit_predict(Xtr, ytr, Xte):
        old = sys.stdout
        sys.stdout = _Quiet()          # silence per-fold "GP fitted" lines
        try:
            gp = v2_module.PhysicsInformedGP()
            gp.fit(Xtr.ravel(), ytr, n_restarts=GP_RESTARTS)
            mu, _ = gp.predict(Xte.ravel())
        finally:
            sys.stdout = old
        return mu
    return fit_predict


def ols_fit_predict(Xtr, ytr, Xte):
    return LinearRegression().fit(Xtr, ytr).predict(Xte)


def ard_gp_fit_predict(Xtr, ytr, Xte):
    """Standard GP: ARD RBF + white noise, inputs and output standardised."""
    sx, sy = StandardScaler(), StandardScaler()
    Xs = sx.fit_transform(Xtr)
    ys = sy.fit_transform(ytr.reshape(-1, 1)).ravel()
    k = (C(1.0, (1e-3, 1e3)) *
         RBF(length_scale=np.ones(Xtr.shape[1]), length_scale_bounds=(1e-2, 1e3))
         + WhiteKernel(0.1, (1e-5, 1e1)))
    gp = GaussianProcessRegressor(kernel=k, normalize_y=False,
                                  n_restarts_optimizer=GP_RESTARTS,
                                  random_state=SEED)
    gp.fit(Xs, ys)
    return sy.inverse_transform(gp.predict(sx.transform(Xte)).reshape(-1, 1)).ravel()


def cubic(x, a, b, c, d):
    return a * x**3 + b * x**2 + c * x + d


def cubic_fit_predict(Xtr, ytr, Xte):
    p, _ = curve_fit(cubic, Xtr.ravel(), ytr, p0=[1, -4, 6, -2], maxfev=20000)
    return cubic(Xte.ravel(), *p)


def cv_predict(fit_predict, X, y, groups=None):
    """LOO-CV if groups is None, otherwise leave-one-group-out."""
    pred = np.full(len(y), np.nan)
    if groups is None:
        splits = [(np.delete(np.arange(len(y)), i), np.array([i]))
                  for i in range(len(y))]
    else:
        splits = [(np.where(groups != g)[0], np.where(groups == g)[0])
                  for g in np.unique(groups)]
    for tr, te in splits:
        try:
            pred[te] = fit_predict(X[tr], y[tr], X[te])
        except Exception:
            pred[te] = np.nan
    return pred


def metrics(y, pred):
    ok = np.isfinite(pred)
    return dict(R2=r2_score(y[ok], pred[ok]),
                RMSE=np.sqrt(mean_squared_error(y[ok], pred[ok])),
                MAE=mean_absolute_error(y[ok], pred[ok]),
                n=int(ok.sum()))


# =============================================================================
# SECTION B: fair predictor comparison (LOO-CV)
# =============================================================================

def section_B(df, v2gp):
    header("B. PREDICTOR COMPARISON, LEAVE-ONE-OUT CV  (n = %d)" % len(df))
    y = df.degradation_rate.values
    sets = {"mu(Ic) alone": ["mean_charge_A"],
            "sigma(Ic) alone": ["std_charge_A"],
            "mu + sigma": ["mean_charge_A", "std_charge_A"],
            "nu = sigma/mu alone": ["variability_index"]}
    models = {"OLS (linear)": ols_fit_predict,
              "ARD GP (RBF + noise)": ard_gp_fit_predict}
    if v2gp is not None:
        models["v2 physics-informed GP"] = v2gp

    rows = []
    for mname, fp in models.items():
        for sname, cols in sets.items():
            if mname.startswith("v2") and len(cols) > 1:
                continue               # v2 GP is 1-D only
            X = df[cols].values
            pred = cv_predict(fp, X, y)
            m = metrics(y, pred)
            rows.append(dict(model=mname, predictors=sname, **m))
            print(f"  {mname:24s} | {sname:20s} | LOO R2 = {m['R2']:7.3f}"
                  f"  RMSE = {m['RMSE']:.4f}  MAE = {m['MAE']:.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, "B_loo_predictor_comparison.csv"),
               index=False)

    # In-sample linear R2 and nested-model F-test
    print("\n  In-sample OLS and nested-model tests:")
    X1 = df[["mean_charge_A"]].values
    X2 = df[["mean_charge_A", "std_charge_A"]].values
    Xs = df[["std_charge_A"]].values
    r2_mu = LinearRegression().fit(X1, y).score(X1, y)
    r2_sd = LinearRegression().fit(Xs, y).score(Xs, y)
    r2_both = LinearRegression().fit(X2, y).score(X2, y)
    n = len(y)
    for name, r2_small in [("sigma added to mu", r2_mu),
                           ("mu added to sigma", r2_sd)]:
        F = (r2_both - r2_small) / ((1 - r2_both) / (n - 3))
        p = 1 - stats.f.cdf(F, 1, n - 3)
        print(f"    {name:20s}: dR2 = {r2_both - r2_small:.3f}, "
              f"F(1,{n-3}) = {F:.2f}, p = {p:.4g}")
    print(f"    R2 mu = {r2_mu:.3f}, R2 sigma = {r2_sd:.3f}, "
          f"R2 both = {r2_both:.3f}")
    print(f"    corr(mu, sigma) = "
          f"{stats.pearsonr(df.mean_charge_A, df.std_charge_A)[0]:.3f}")
    return res


# =============================================================================
# SECTION C: partial correlations
# =============================================================================

def partial_corr(x, y, z):
    """Pearson partial correlation of x and y controlling for z."""
    rx = x - LinearRegression().fit(z.reshape(-1, 1), x).predict(z.reshape(-1, 1))
    ry = y - LinearRegression().fit(z.reshape(-1, 1), y).predict(z.reshape(-1, 1))
    r, _ = stats.pearsonr(rx, ry)
    n = len(x)
    t = r * np.sqrt((n - 3) / max(1 - r**2, 1e-12))
    p = 2 * (1 - stats.t.cdf(abs(t), n - 3))
    return r, p


def section_C(df):
    header("C. PARTIAL CORRELATIONS WITH D")
    D = df.degradation_rate.values
    mu = df.mean_charge_A.values
    sd = df.std_charge_A.values
    for lbl, x in [("mu(Ic)", mu), ("sigma(Ic)", sd)]:
        r, p = stats.pearsonr(x, D)
        rho, ps = stats.spearmanr(x, D)
        print(f"  {lbl:10s}: Pearson r = {r:.3f} (p = {p:.3g}), "
              f"Spearman rho = {rho:.3f} (p = {ps:.3g})")
    r, p = partial_corr(sd, D, mu)
    print(f"  sigma | mu : partial r = {r:.3f} (p = {p:.3g})")
    r, p = partial_corr(mu, D, sd)
    print(f"  mu | sigma : partial r = {r:.3f} (p = {p:.3g})")


# =============================================================================
# SECTION D: leave-one-group-out
# =============================================================================

def section_D(df, v2gp):
    header("D. LEAVE-ONE-GROUP-OUT CV  (can the model predict an unseen group?)")
    print("  Groups:", df.group.value_counts().to_dict())
    y = df.degradation_rate.values
    g = df.group.values
    cands = [("OLS", "mu(Ic)", ols_fit_predict, ["mean_charge_A"]),
             ("OLS", "sigma(Ic)", ols_fit_predict, ["std_charge_A"]),
             ("OLS", "mu + sigma", ols_fit_predict,
              ["mean_charge_A", "std_charge_A"]),
             ("ARD GP", "mu(Ic)", ard_gp_fit_predict, ["mean_charge_A"]),
             ("ARD GP", "sigma(Ic)", ard_gp_fit_predict, ["std_charge_A"]),
             ("ARD GP", "mu + sigma", ard_gp_fit_predict,
              ["mean_charge_A", "std_charge_A"]),
             ("Cubic", "sigma(Ic)", cubic_fit_predict, ["std_charge_A"])]
    if v2gp is not None:
        cands += [("v2 GP", "mu(Ic)", v2gp, ["mean_charge_A"]),
                  ("v2 GP", "sigma(Ic)", v2gp, ["std_charge_A"])]
    rows = []
    for mname, sname, fp, cols in cands:
        pred = cv_predict(fp, df[cols].values, y, groups=g)
        m = metrics(y, pred)
        per_group = {grp: np.sqrt(np.nanmean((pred[g == grp] - y[g == grp])**2))
                     for grp in np.unique(g)}
        rows.append(dict(model=mname, predictors=sname, **m,
                         **{f"RMSE_{k}": v for k, v in per_group.items()}))
        pg = "  ".join(f"{k}:{v:.3f}" for k, v in per_group.items())
        print(f"  {mname:7s} | {sname:11s} | LOGO R2 = {m['R2']:8.3f}  "
              f"RMSE = {m['RMSE']:.4f} | per-group RMSE  {pg}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "D_logo_cv.csv"),
                              index=False)
    print("\n  Reading: if R2 collapses here while LOO R2 is high, the LOO")
    print("  result was driven by recognising groups, not by a relationship")
    print("  that transfers to new operating conditions.")


# =============================================================================
# SECTION E: inside the arbitrary group only
# =============================================================================

def section_E(df, v2gp):
    a = df[df.group == "arbitrary"]
    header("E. ARBITRARY GROUP ONLY  (n = %d)" % len(a))
    D = a.degradation_rate.values
    for col, lbl in [("mean_charge_A", "mu(Ic)"), ("std_charge_A", "sigma(Ic)"),
                     ("variability_index", "nu")]:
        r, p = stats.pearsonr(a[col], D)
        rho, ps = stats.spearmanr(a[col], D)
        print(f"  {lbl:10s}: range {a[col].min():.3f} to {a[col].max():.3f} | "
              f"Pearson r = {r:6.3f} (p = {p:.3g}) | "
              f"Spearman rho = {rho:6.3f} (p = {ps:.3g})")
    r, p = partial_corr(a.std_charge_A.values, D, a.mean_charge_A.values)
    print(f"  sigma | mu : partial r = {r:.3f} (p = {p:.3g})")
    r, p = partial_corr(a.mean_charge_A.values, D, a.std_charge_A.values)
    print(f"  mu | sigma : partial r = {r:.3f} (p = {p:.3g})")

    print("\n  LOO-CV inside the arbitrary group:")
    models = [("OLS", ols_fit_predict), ("ARD GP", ard_gp_fit_predict)]
    if v2gp is not None:
        models.append(("v2 GP", v2gp))
    for mname, fp in models:
        for sname, cols in [("mu(Ic)", ["mean_charge_A"]),
                            ("sigma(Ic)", ["std_charge_A"]),
                            ("mu + sigma", ["mean_charge_A", "std_charge_A"])]:
            if mname == "v2 GP" and len(cols) > 1:
                continue
            m = metrics(D, cv_predict(fp, a[cols].values, D))
            print(f"    {mname:7s} | {sname:11s} | LOO R2 = {m['R2']:7.3f}  "
                  f"RMSE = {m['RMSE']:.4f}")


# =============================================================================
# SECTION F: cubic law robustness
# =============================================================================

def section_F(df):
    header("F. CUBIC LAW  D = a s^3 + b s^2 + c s + d")
    x = df.std_charge_A.values
    y = df.degradation_rate.values
    p, _ = curve_fit(cubic, x, y, p0=[1, -4, 6, -2], maxfev=20000)
    print(f"  Full-data fit: a = {p[0]:.4f}, b = {p[1]:.4f}, "
          f"c = {p[2]:.4f}, d = {p[3]:.4f}, "
          f"in-sample R2 = {r2_score(y, cubic(x, *p)):.4f}")
    m = metrics(y, cv_predict(cubic_fit_predict, x.reshape(-1, 1), y))
    print(f"  LOO-CV R2 = {m['R2']:.4f}, RMSE = {m['RMSE']:.4f}")

    print(f"  Distinct sigma clusters (rounded to 0.1 A): "
          f"{np.unique(np.round(x, 1)).size} values over n = {len(x)} cells")

    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(x), len(x))
        try:
            pb, _ = curve_fit(cubic, x[idx], y[idx], p0=p, maxfev=20000)
            boots.append(pb)
        except Exception:
            pass
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    print(f"  Bootstrap 95% CIs ({len(boots)} successful resamples):")
    for name, est, l, h in zip("abcd", p, lo, hi):
        print(f"    {name} = {est:8.4f}   [{l:8.4f}, {h:8.4f}]")
    pd.DataFrame(boots, columns=list("abcd")).to_csv(
        os.path.join(OUT_DIR, "F_cubic_bootstrap.csv"), index=False)


# =============================================================================
# SECTION G: raw-data diagnostics (needs the dataset)
# =============================================================================

def read_file_cycles(path, v2):
    df = v2.load_excel_file(path)
    if df is None:
        return None
    return df


def section_G(v2, all_results, df):
    header("G1. CYCLE_INDEX RANGES PER FILE  (do the two workbooks overlap?)")
    rows = []
    for bid in sorted(df.battery_id.astype(int)):
        meta = v2.BATTERY_META[bid]
        f20, cyc = v2.find_battery_files(DATASET_ROOT, meta[3], bid)
        info = dict(battery_id=bid, folder_type=meta[3])
        ranges = {}
        for tag, path in [("first20", f20), ("cycles", cyc)]:
            d = v2.load_excel_file(path) if path else None
            if d is None:
                info[f"{tag}_min"] = info[f"{tag}_max"] = np.nan
                continue
            ci = d["Cycle_Index"]
            info[f"{tag}_min"], info[f"{tag}_max"] = int(ci.min()), int(ci.max())
            info[f"{tag}_n_cycles"] = int(ci.nunique())
            ranges[tag] = set(ci.unique())
        info["overlap_cycles"] = (len(ranges["first20"] & ranges["cycles"])
                                  if len(ranges) == 2 else np.nan)
        rows.append(info)
    fr = pd.DataFrame(rows)
    fr.to_csv(os.path.join(OUT_DIR, "file_cycle_ranges.csv"), index=False)
    print(fr.head(12).to_string(index=False))
    n_ov = int((fr.overlap_cycles > 0).sum())
    print(f"\n  Cells whose two files share Cycle_Index values: {n_ov} of {len(fr)}")
    if n_ov:
        print("  WARNING: v2 groups rows by Cycle_Index after concatenating both")
        print("  files, so overlapping indices merge two different cycles into")
        print("  one. This would distort per-cycle capacity and mean current.")

    header("G2. PER-CYCLE CHARGE CURRENT FOR EXAMPLE CELLS")
    ex_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (bid, lbl) in zip(axes.ravel(), EXAMPLE_CELLS.items()):
        if bid not in v2.BATTERY_META:
            continue
        data = v2.load_battery_data(DATASET_ROOT, bid)
        if data is None:
            ax.set_title(f"#{bid} not found"); continue
        summ = v2.compute_cycle_summary(data)
        # charge duration (rows) per cycle and max charge current
        cnt = data[data["Current(A)"] > 0.05].groupby("Cycle_Index").size()
        summ["n_charge_rows"] = summ["cycle"].map(cnt)
        summ["battery_id"] = bid
        ex_rows.append(summ)
        ax.plot(summ.cycle, summ.mean_charge_current, "o-", ms=3,
                label="per-cycle mean charge I")
        ax.plot(summ.cycle, summ.max_charge_current, "s", ms=2, alpha=0.6,
                label="per-cycle max charge I")
        ax.set_title(f"#{bid} ({lbl}): sigma of means = "
                     f"{summ.mean_charge_current.std():.3f} A")
        ax.set_xlabel("Cycle_Index"); ax.set_ylabel("Current (A)")
        ax.legend(fontsize=8)
        print(f"\n  #{bid} ({lbl}): first 25 cycles")
        print(summ[["cycle", "mean_charge_current", "max_charge_current",
                    "n_charge_rows", "discharge_capacity"]].head(25)
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    fig.suptitle("R2. Per-cycle charge current, example cells")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"R2_per_cycle_current.{ext}"), dpi=300)
    plt.close(fig)
    if ex_rows:
        pd.concat(ex_rows).to_csv(os.path.join(OUT_DIR,
                                  "per_cycle_examples.csv"), index=False)

    header("G3. FEATURES FROM CYCLES 21+ ONLY  (remaining-cycles file)")
    rows = []
    for r in all_results:
        bid = int(r["battery_id"])
        meta = v2.BATTERY_META[bid]
        _, cyc = v2.find_battery_files(DATASET_ROOT, meta[3], bid)
        d = v2.load_excel_file(cyc) if cyc else None
        if d is None:
            continue
        s = v2.compute_cycle_summary(d).dropna(subset=["discharge_capacity"])
        if len(s) < 20:
            continue
        q0 = s.discharge_capacity.head(5).mean()
        cr = s.discharge_capacity.values / q0 * 100
        D = -stats.linregress(s.cycle.values, cr).slope
        rows.append(dict(battery_id=bid,
                         mu_21=s.mean_charge_current.mean(),
                         sigma_21=s.mean_charge_current.std(),
                         D_21=D, Q0_21=q0, n_21=len(s)))
    g3 = pd.DataFrame(rows).merge(df, on="battery_id")
    g3.to_csv(os.path.join(OUT_DIR, "G3_cycles21plus.csv"), index=False)
    if len(g3) > 5:
        for col in ["mu_21", "sigma_21"]:
            r, p = stats.pearsonr(g3[col], g3.D_21)
            print(f"  {col:9s} vs D_21: r = {r:.3f} (p = {p:.3g})")
        fx = g3[g3.folder_type == "fixed"]
        print("\n  Fixed cells, sigma(Ic) full vs cycles 21+:")
        print(fx[["battery_id", "std_charge_A", "sigma_21", "mean_charge_A",
                  "mu_21"]].to_string(index=False,
                                      float_format=lambda v: f"{v:.3f}"))

    header("G4. DISCHARGE CAPACITY DEFINITION AND IMPLIED NOMINAL CAPACITY")
    rows = []
    for bid in sorted(df.battery_id.astype(int))[:]:
        data = v2.load_battery_data(DATASET_ROOT, bid)
        if data is None:
            continue
        first = data[data.Cycle_Index <= 5]
        dis = first[first["Current(A)"] < -0.05]
        chg = first[first["Current(A)"] > 0.05]
        per = dis.groupby("Cycle_Index")["Capacity(Ah)"]
        rows.append(dict(battery_id=bid,
                         Q0_max=per.max().mean(),
                         Q0_range=(per.max() - per.min()).mean(),
                         Q0_reg_at_dis_start=per.first().mean(),
                         max_charge_I=chg["Current(A)"].max()))
    g4 = pd.DataFrame(rows).merge(df[["battery_id", "group"]], on="battery_id")
    g4.to_csv(os.path.join(OUT_DIR, "G4_capacity_definitions.csv"), index=False)
    print(g4.groupby("group")[["Q0_max", "Q0_range", "Q0_reg_at_dis_start",
                               "max_charge_I"]].mean()
          .to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n  If Q0_reg_at_dis_start is about 0, the register resets at")
    print("  discharge onset and Q0_max is the true discharge capacity.")
    print("  max_charge_I of the fixed 1C cells approximates the 1C current,")
    print("  i.e. the nominal capacity used by the test protocol (in Ah).")


# =============================================================================
# FIGURES R1, R3, R4
# =============================================================================

COL = {"arbitrary": "#3A7DC9", "fixed_1C": "#2CA02C",
       "fixed_2C": "#F7B731", "fixed_3C": "#E07B39"}


def figures(df):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for g, sub in df.groupby("group"):
        ax[0].scatter(sub.mean_charge_A, sub.std_charge_A, s=40,
                      color=COL.get(g, "grey"), label=g, alpha=0.85)
        ax[1].scatter(sub.std_charge_A, sub.degradation_rate, s=40,
                      color=COL.get(g, "grey"), label=g, alpha=0.85)
    ax[0].set_xlabel("mu(Ic) (A)"); ax[0].set_ylabel("sigma(Ic) (A)")
    ax[0].set_title("(a) Predictor collinearity by group")
    ax[1].set_xlabel("sigma(Ic) (A)"); ax[1].set_ylabel("D (%/cycle)")
    ax[1].set_title("(b) D vs sigma(Ic), coloured by group")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"R1_groups.{ext}"), dpi=300)
    plt.close(fig)

    a = df[df.group == "arbitrary"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for axi, col, lbl in zip(ax, ["mean_charge_A", "std_charge_A",
                                  "variability_index"],
                             ["mu(Ic) (A)", "sigma(Ic) (A)", "nu"]):
        axi.scatter(a[col], a.degradation_rate, s=35, color=COL["arbitrary"])
        r, p = stats.pearsonr(a[col], a.degradation_rate)
        axi.set_title(f"Arbitrary only: r = {r:.2f}, p = {p:.3g}")
        axi.set_xlabel(lbl); axi.set_ylabel("D (%/cycle)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"R3_arbitrary_only.{ext}"), dpi=300)
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-log", default=None,
                    help="v2 console log to rebuild features from "
                         "(skips raw-data diagnostics)")
    args = ap.parse_args()

    sys.stdout = Tee(os.path.join(OUT_DIR, "revision_log.txt"))
    header("REVISION ANALYSIS  (NEXRES-D-26-00964)")

    v2 = all_results = None
    if args.from_log:
        print(f"  Source: per-battery lines in {args.from_log}")
        df = load_from_log(args.from_log)
        try:
            import battery_analysis_pipeline_v2 as v2
        except ImportError:
            v2 = None
    else:
        print(f"  Source: dataset at {DATASET_ROOT}")
        v2, all_results, df = load_from_dataset(DATASET_ROOT)

    df = add_groups(df).dropna(subset=["mean_charge_A", "std_charge_A",
                                       "degradation_rate"]).reset_index(drop=True)
    df.to_csv(os.path.join(OUT_DIR, "battery_features.csv"), index=False)

    header("A. DATA SUMMARY")
    print(f"  Cells analysed: {len(df)}")
    print(df.groupby("group")[["mean_charge_A", "std_charge_A",
                               "variability_index", "degradation_rate",
                               "Q0"]].agg(["mean", "std", "count"])
          .round(3).to_string())

    v2gp = make_v2_gp(v2)
    section_B(df, v2gp)
    section_C(df)
    section_D(df, v2gp)
    section_E(df, v2gp)
    section_F(df)
    figures(df)
    if all_results is not None:
        section_G(v2, all_results, df)
    else:
        print("\n  Section G skipped (needs the raw dataset).")

    header("DONE")
    print(f"  All outputs in {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()
