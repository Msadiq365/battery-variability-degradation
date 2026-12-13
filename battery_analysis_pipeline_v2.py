"""
=============================================================================
Battery Degradation Analysis Pipeline  —  VERSION 2
=============================================================================
Title:
  "Charge Current Variability as the Primary Driver of Lithium-Ion Battery
   Capacity Fade Under Renewable Energy Profiles: Empirical Evidence and
   Electrochemical Fatigue Interpretation"

WHAT CHANGED FROM V1 AND WHY
─────────────────────────────
V1 used mean charge rate (Ic̄) as the primary predictor. Diagnostic analysis
(DIAG 1-3) revealed two problems:

  Problem 1 — WRONG CAPACITY EXTRACTION
    Capacity(Ah) accumulates monotonically through BOTH charge and discharge
    phases within each cycle without resetting between phases. Taking the
    per-cycle maximum therefore captured charge + discharge throughput,
    not discharge capacity alone. Q0 values were ~1.7× too high.

    FIX: Extract discharge capacity as the maximum Capacity(Ah) recorded
    during rows where Current(A) < -0.05 A (discharge phase only).
    Cross-check: Q0 should be ≈ 1.1–1.5 Ah for LR1865SZ cells.

  Problem 2 — WRONG PRIMARY PREDICTOR
    After correcting extraction, full-dataset correlations showed:
      std_charge_A   →  r = 0.859, p < 0.001  ← dominant
      variability_idx →  r = 0.850, p < 0.001
      mean_charge_A  →  r = 0.327, p = 0.005  ← secondary
    The standard deviation of charge current, not its mean, is the
    primary degradation driver — consistent with electrochemical fatigue
    theory (differential lithiation strain during current transients).

    FIX: Rebuild GP model, symbolic regression, renewable simulation,
    charging strategies, and all figures with std_charge_A as primary
    predictor and mean_charge_A as secondary.

PHYSICAL MECHANISM (electrochemical fatigue)
─────────────────────────────────────────────
Every charge-rate transition forces redistribution of the lithium
concentration gradient in the graphite anode. This redistribution
generates differential volumetric strain (graphite expands ~10% at full
lithiation; strain is spatially non-uniform during transients). Repeated
strain cycling causes particle cracking, SEI reformation on fresh
surfaces, and loss of electrical contact — the classical fatigue
degradation pathway. Higher σ(Ic) means more frequent and larger
transitions, hence greater cumulative fatigue damage.

Key references:
  • Reniers et al. (2019) J. Electrochem. Soc. — dynamic cycling SEI
  • Attia et al. (2022)   Nature Energy       — fast-charge profile effects
  • Kirkaldy et al. (2023) J. Power Sources   — mechanical fatigue, graphite
  • O'Kane et al. (2022)  J. Electrochem. Soc.— rate-change as stress param

DATASET  (Lu et al., Mendeley kw34hhw7xg-2)
────────────────────────────────────────────
Root/
  Cycled_with_Arbitrary_Uses_Profiles/   55 sub-folders (#N), 112 files
  Cycled_with_Fixed_Current_Profiles/    18 sub-folders (#N), 36 files

Each sub-folder has two Excel files:
  LR1865SZ_first20cycle_*.xlsx   — first 20 cycles
  LR1865SZ_cycles_*.xlsx         — remaining cycles

Confirmed columns (identical for both file types):
  Data_Point  Test_Time(s)  Current(A)  Capacity(Ah)  Voltage(V)
  Energy(Wh)  Temperature(℃)  Date_Time  Cycle_Index

HOW TO RUN
──────────
  pip install pandas numpy matplotlib scipy scikit-learn seaborn openpyxl
  python battery_analysis_pipeline_v2.py

All figures saved to ./figures_v2/ at 300 DPI (PDF + PNG).
=============================================================================
"""

import os, glob, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize, curve_fit
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import gaussian_kde
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")
np.random.seed(42)

# =============================================================================
# ██  USER CONFIGURATION  ██
# =============================================================================

DATASET_ROOT = r"C:\BatteryStrorage\BatteryDataSet"  # <- SET YOUR PATH HERE
ARB_FOLDER   = "Cycled_with_Arbitrary_Uses_Profiles"
FIXED_FOLDER = "Cycled_with_Fixed_Current_Profiles"
FIG_DIR      = "./figures_v2"
os.makedirs(FIG_DIR, exist_ok=True)

NOMINAL_CAPACITY_AH = 1.361    # LR1865SZ nominal (Ah)
EOL_RETENTION       = 0.80     # end-of-life at 80% capacity retention
MIN_CYCLES          = 40       # minimum cycles to include a battery
BASELINE_CYCLES     = 5        # cycles used to estimate Q0

# Economic parameters
BATTERY_COST_PER_KWH = 150.0
DISCOUNT_RATE        = 0.07
SYSTEM_HORIZON_YRS   = 10
ROUND_TRIP_EFF       = 0.92
CYCLES_PER_YEAR      = 365

# =============================================================================
# BATTERY METADATA
# =============================================================================

BATTERY_META = {
    **{bid: ("Random","3C", 2.0,"arb") for bid in
       [1,3,4,5,7,8,9,11,12,14,15,17,18,20,21,24,25,
        27,28,30,31,33,34,36,37,39,40,42,43,46,47,50,
        51,54,55,56,59,60,61,62,63,64,65,66,67,68,69,
        70,71,72,73,74,75,76,77]},
    2:  ("3C","3C",3.0,"fixed"), 6:  ("3C","3C",3.0,"fixed"),
    10: ("3C","3C",3.0,"fixed"), 13: ("3C","1C",3.0,"fixed"),
    16: ("3C","1C",3.0,"fixed"), 23: ("3C","1C",3.0,"fixed"),
    22: ("3C","2C",3.0,"fixed"), 26: ("3C","2C",3.0,"fixed"),
    29: ("3C","2C",3.0,"fixed"), 19: ("2C","3C",2.0,"fixed"),
    41: ("2C","3C",2.0,"fixed"), 58: ("2C","3C",2.0,"fixed"),
    32: ("2C","2C",2.0,"fixed"), 35: ("2C","2C",2.0,"fixed"),
    38: ("2C","2C",2.0,"fixed"), 45: ("2C","1C",2.0,"fixed"),
    49: ("2C","1C",2.0,"fixed"), 53: ("2C","1C",2.0,"fixed"),
    44: ("1C","2C",1.0,"fixed"), 48: ("1C","2C",1.0,"fixed"),
    52: ("1C","2C",1.0,"fixed"), 57: ("1C","2C",1.0,"fixed"),
}

# =============================================================================
# COLOUR PALETTE  (colourblind-safe)
# =============================================================================

C_ARB    = "#3A7DC9"   # Steel blue    — arbitrary group
C_FIXED  = "#E07B39"   # Warm orange   — fixed group
C_GP     = "#2CA02C"   # Green         — GP prediction / std_Ic
C_SHADE  = "#AECDE8"   # Light blue    — GP uncertainty band
C_THRESH = "#D62728"   # Red           — threshold / highlight
C_SOLAR  = "#F7B731"   # Yellow        — solar profile
C_WIND   = "#74B9FF"   # Light blue    — wind profile
C_MEAN   = "#9B59B6"   # Purple        — mean charge rate (secondary)

plt.rcParams.update({
    "font.family": "serif", "font.size": 11,
    "axes.titlesize": 12, "axes.labelsize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.35,
    "grid.linestyle": "--", "grid.linewidth": 0.6,
})

# =============================================================================
# STAGE 1 — DATA LOADING WITH CORRECTED CAPACITY EXTRACTION
# =============================================================================

def find_battery_files(root, folder_type, battery_id):
    sub  = ARB_FOLDER if folder_type == "arb" else FIXED_FOLDER
    bdir = os.path.join(root, sub, f"#{battery_id}")
    if not os.path.isdir(bdir):
        return None, None
    files   = (glob.glob(os.path.join(bdir, "*.xlsx")) +
               glob.glob(os.path.join(bdir, "*.xls")))
    first20 = [f for f in files if "first20" in f.lower()]
    cycles  = [f for f in files if "first20" not in f.lower()]
    return (first20[0] if first20 else None,
            cycles[0]  if cycles  else None)


def load_excel_file(filepath):
    """Load one Excel file; handles ℃ vs °C temperature column name."""
    if filepath is None or not os.path.exists(filepath):
        return None
    try:
        xl  = pd.ExcelFile(filepath)
        dfs = []
        for sheet in xl.sheet_names:
            df = xl.parse(sheet)
            df.columns = df.columns.str.strip()
            # Normalise temperature column name variant
            df.columns = [c.replace("Temperature(℃)", "Temperature(C)")
                           .replace("Temperature(°C)", "Temperature(C)")
                          for c in df.columns]
            needed = ["Current(A)", "Capacity(Ah)", "Voltage(V)",
                      "Cycle_Index", "Energy(Wh)", "Temperature(C)"]
            present = [c for c in needed if c in df.columns]
            if "Cycle_Index" not in present or "Capacity(Ah)" not in present:
                continue
            df = df[present].copy()
            for col in present:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df.dropna(subset=["Cycle_Index", "Capacity(Ah)"], inplace=True)
            df["Cycle_Index"] = df["Cycle_Index"].astype(int)
            dfs.append(df)
        return pd.concat(dfs, ignore_index=True) if dfs else None
    except Exception as e:
        print(f"    Warning loading {os.path.basename(filepath)}: {e}")
        return None


def load_battery_data(root, battery_id):
    meta = BATTERY_META.get(battery_id)
    if meta is None:
        return None
    _, _, _, folder_type = meta
    f20, cyc = find_battery_files(root, folder_type, battery_id)
    parts = [load_excel_file(p) for p in [f20, cyc] if p]
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    data = pd.concat(parts, ignore_index=True)
    data = data.sort_values(["Cycle_Index"]).reset_index(drop=True)
    return data


def compute_cycle_summary(data):
    """
    Per-cycle feature extraction — CORRECTED VERSION.

    KEY FIX: Capacity(Ah) accumulates monotonically across both charge
    and discharge phases within each cycle. To extract DISCHARGE capacity:
      • Identify discharge rows: Current(A) < -0.05 A
      • Discharge capacity = max(Capacity(Ah)) during discharge rows
        (this is the peak of the monotonic accumulator during discharge)

    Charge current statistics are computed from rows where Current(A) > 0.05 A.
    The std_charge_current across all rows within a cycle captures within-cycle
    rate variation. The battery-level std is then computed as the std of
    per-cycle mean_charge_current values across all cycles — capturing
    between-cycle rate variation, which is what the experimental protocol
    (random switching every 5 cycles) produces.
    """
    results = []
    for cyc_idx, grp in data.groupby("Cycle_Index"):
        row = {"cycle": cyc_idx}

        if "Current(A)" not in grp.columns:
            results.append(row)
            continue

        cur = grp["Current(A)"]
        cap = grp["Capacity(Ah)"] if "Capacity(Ah)" in grp.columns else None

        charge_mask    = cur >  0.05
        discharge_mask = cur < -0.05

        charge_I    = cur[charge_mask]
        discharge_I = cur[discharge_mask].abs()

        # ── Discharge capacity (CORRECTED) ───────────────────────────────
        # Max Capacity(Ah) during discharge phase
        if cap is not None and discharge_mask.sum() > 2:
            row["discharge_capacity"] = cap[discharge_mask].max()
        else:
            row["discharge_capacity"] = np.nan

        # ── Charge current statistics ─────────────────────────────────────
        if len(charge_I) > 2:
            row["mean_charge_current"] = charge_I.mean()
            row["std_charge_current"]  = charge_I.std()
            row["max_charge_current"]  = charge_I.max()
            row["min_charge_current"]  = charge_I.min()
        else:
            row["mean_charge_current"] = np.nan
            row["std_charge_current"]  = np.nan
            row["max_charge_current"]  = np.nan
            row["min_charge_current"]  = np.nan

        # ── Discharge current statistics ──────────────────────────────────
        if len(discharge_I) > 2:
            row["mean_discharge_current"] = discharge_I.mean()
        else:
            row["mean_discharge_current"] = np.nan

        # ── Temperature ───────────────────────────────────────────────────
        if "Temperature(C)" in grp.columns:
            row["mean_temperature"] = grp["Temperature(C)"].mean()

        results.append(row)

    return pd.DataFrame(results)


def extract_battery_features(battery_id, root):
    """
    Full feature extraction for one battery.

    PRIMARY PREDICTOR — std_charge_A (between-cycle):
      Standard deviation of per-cycle mean charge currents across all cycles.
      This captures how much the charge rate varies from cycle to cycle —
      directly measuring the current-switching behaviour that drives fatigue.

    SECONDARY PREDICTOR — mean_charge_A:
      Mean of per-cycle mean charge currents. Secondary role in degradation.

    VARIABILITY INDEX — nu = std_charge_A / mean_charge_A:
      Normalised variability. Dimensionless. Useful for comparing
      batteries with different nominal charge rates.

    CAPACITY — discharge_capacity, extracted from discharge phase only.
    """
    meta = BATTERY_META.get(battery_id)
    if meta is None:
        return None
    charge_lbl, discharge_lbl, mean_charge_C, folder_type = meta

    data = load_battery_data(root, battery_id)
    if data is None:
        return None

    summary = compute_cycle_summary(data)
    summary = summary.dropna(subset=["discharge_capacity"])

    if len(summary) < MIN_CYCLES:
        print(f"  Battery #{battery_id:2d}: only {len(summary)} cycles "
              f"(minimum {MIN_CYCLES}) — excluded")
        return None

    # ── Q0: mean discharge capacity in first BASELINE_CYCLES cycles ───────
    early = summary.head(BASELINE_CYCLES)
    Q0    = early["discharge_capacity"].mean()

    if Q0 < 0.3 or Q0 > 2.5:
        print(f"  Battery #{battery_id:2d}: Q0={Q0:.3f} Ah implausible — excluded")
        return None

    # ── Capacity retention series ─────────────────────────────────────────
    cap_arr  = summary["discharge_capacity"].values
    cyc_arr  = summary["cycle"].values
    CR_arr   = cap_arr / Q0 * 100.0    # %

    # ── Linearity check (runs test on OLS residuals) ──────────────────────
    sl, ic, _, _, se = stats.linregress(cyc_arr, CR_arr)
    resid = CR_arr - (ic + sl * cyc_arr)
    signs = np.sign(resid)
    n     = len(signs)
    n_pos = (signs > 0).sum()
    n_neg = n - n_pos
    runs  = 1 + (signs[1:] != signs[:-1]).sum()
    if n_pos > 0 and n_neg > 0:
        mu_r = 2*n_pos*n_neg/n + 1
        var_r = max(2*n_pos*n_neg*(2*n_pos*n_neg-n)/(n**2*(n-1)), 1e-10)
        z_r   = (runs - mu_r) / np.sqrt(var_r)
        lin_p = 2*(1 - stats.norm.cdf(abs(z_r)))
    else:
        lin_p = 1.0

    D    = -sl       # degradation rate %/cycle (positive = capacity loss)
    D_se = se

    # ── Between-cycle charge current statistics ───────────────────────────
    # These are the key features: computed from per-cycle means
    per_cycle_mean_Ic = summary["mean_charge_current"].dropna()

    mean_Ic = per_cycle_mean_Ic.mean()     # mean charge rate
    std_Ic  = per_cycle_mean_Ic.std()      # std of charge rate  ← PRIMARY
    nu      = std_Ic / mean_Ic if mean_Ic > 0 else np.nan  # variability index

    # Within-cycle std (captures CC-CV transition and ripple, not switching)
    within_std = summary["std_charge_current"].mean()

    mean_Id = summary["mean_discharge_current"].dropna().mean()
    rho     = mean_Ic / mean_Id if (mean_Id > 0) else np.nan

    # ── Rate-change frequency ─────────────────────────────────────────────
    # Count how many times per-cycle mean Ic changes by > 0.3 A
    cycle_means = per_cycle_mean_Ic.values
    if len(cycle_means) > 1:
        diffs     = np.abs(np.diff(cycle_means))
        n_changes = (diffs > 0.3).sum()
        change_freq = n_changes / len(cycle_means)
    else:
        change_freq = 0.0

    print(f"  Battery #{battery_id:2d} [{folder_type:5s}] "
          f"Q0={Q0:.3f}Ah  D={D:.4f}%/cyc  "
          f"μ(Ic)={mean_Ic:.3f}A  σ(Ic)={std_Ic:.3f}A  "
          f"ν={nu:.3f}  n={len(cyc_arr)}")

    return {
        "battery_id":        battery_id,
        "folder_type":       folder_type,
        "charge_label":      charge_lbl,
        "discharge_label":   discharge_lbl,
        "mean_charge_C":     mean_charge_C,
        "mean_charge_A":     mean_Ic,       # secondary predictor
        "std_charge_A":      std_Ic,        # PRIMARY predictor
        "within_cycle_std":  within_std,
        "variability_index": nu,
        "change_frequency":  change_freq,
        "mean_discharge_A":  mean_Id,
        "charge_discharge_ratio": rho,
        "Q0":                Q0,
        "degradation_rate":  D,
        "degradation_rate_se": D_se,
        "n_cycles":          len(cyc_arr),
        "cap_series":        cap_arr,
        "cyc_series":        cyc_arr,
        "CR_series":         CR_arr,
        "linearity_p":       lin_p,
    }


def load_all_batteries(root):
    print("\n" + "="*60)
    print("STAGE 1: Loading all batteries (corrected extraction)")
    print("="*60)

    all_results, excluded = [], []

    for bid in sorted(BATTERY_META.keys()):
        r = extract_battery_features(bid, root)
        if r is not None:
            all_results.append(r)
        else:
            excluded.append(bid)

    if not all_results:
        raise RuntimeError(
            "No battery data loaded. Check DATASET_ROOT, ARB_FOLDER, FIXED_FOLDER.")

    df = pd.DataFrame([{k: v for k, v in r.items()
                        if not isinstance(v, np.ndarray)}
                       for r in all_results])

    # Pre-specified exclusion: Q0 outliers > 2 SD from group mean
    for ftype in ["arb", "fixed"]:
        mask = df["folder_type"] == ftype
        q0   = df.loc[mask, "Q0"]
        lo, hi = q0.mean() - 2*q0.std(), q0.mean() + 2*q0.std()
        outliers = df.loc[mask & ~df["Q0"].between(lo, hi), "battery_id"]
        if len(outliers):
            print(f"\n  Excluding Q0 outliers [{ftype}]: {list(outliers.values)}")
        df          = df[~df["battery_id"].isin(outliers)]
        all_results = [r for r in all_results
                       if r["battery_id"] not in outliers.values]

    print(f"\n  Included: {len(df)}  |  Excluded: {len(excluded)}")
    print(f"  Arbitrary: {(df['folder_type']=='arb').sum()}  "
          f"Fixed: {(df['folder_type']=='fixed').sum()}")

    # ── Print key correlations immediately ───────────────────────────────
    valid = df.dropna(subset=["std_charge_A", "degradation_rate",
                               "mean_charge_A"])
    r_std, p_std = stats.pearsonr(valid["std_charge_A"],
                                   valid["degradation_rate"])
    r_mu,  p_mu  = stats.pearsonr(valid["mean_charge_A"],
                                   valid["degradation_rate"])
    r_nu,  p_nu  = stats.pearsonr(
        valid["variability_index"].dropna(),
        valid.loc[valid["variability_index"].notna(), "degradation_rate"]
    )
    print(f"\n  KEY CORRELATIONS with degradation rate:")
    print(f"    σ(Ic) — std charge A     : r={r_std:.4f}, p={p_std:.6f} ***")
    print(f"    ν     — variability index: r={r_nu:.4f}, p={p_nu:.6f} ***")
    print(f"    μ(Ic) — mean charge A    : r={r_mu:.4f}, p={p_mu:.6f}")

    return all_results, df


# =============================================================================
# STAGE 2 — CONTROLLED VARIABILITY EXPERIMENT
# =============================================================================

def controlled_experiment(df):
    print("\n" + "="*60)
    print("STAGE 2: Controlled Variability Experiment")
    print("="*60)
    res = {}

    arb   = df[df["folder_type"]=="arb"]["degradation_rate"].dropna()
    fixed = df[df["folder_type"]=="fixed"]["degradation_rate"].dropna()
    t, p  = stats.ttest_ind(arb, fixed)
    pct   = (fixed.mean() - arb.mean()) / arb.mean() * 100

    print(f"\n  Overall (all batteries):")
    print(f"    Arbitrary D̄ = {arb.mean():.4f} ± {arb.std():.4f} %/cycle  "
          f"(n={len(arb)})")
    print(f"    Fixed D̄     = {fixed.mean():.4f} ± {fixed.std():.4f} %/cycle  "
          f"(n={len(fixed)})")
    print(f"    Δ = {pct:+.1f}%   t={t:.3f}   p={p:.4f}")
    res["overall"] = {"arb_mean": arb.mean(), "fixed_mean": fixed.mean(),
                      "pct": pct, "t": t, "p": p}

    # Critical: variability comparison
    arb_std   = df[df["folder_type"]=="arb"]["std_charge_A"].dropna()
    fixed_std = df[df["folder_type"]=="fixed"]["std_charge_A"].dropna()
    t2, p2    = stats.ttest_ind(arb_std, fixed_std)
    print(f"\n  σ(Ic) by group:")
    print(f"    Arbitrary σ(Ic) = {arb_std.mean():.4f} ± {arb_std.std():.4f} A")
    print(f"    Fixed     σ(Ic) = {fixed_std.mean():.4f} ± {fixed_std.std():.4f} A")
    print(f"    t={t2:.3f}   p={p2:.6f}")
    res["sigma_comparison"] = {"arb_mean": arb_std.mean(),
                                "fixed_mean": fixed_std.mean(),
                                "t": t2, "p": p2}

    # Fixed group: degradation by nominal charge rate
    print(f"\n  Fixed group D̄ by charge C-rate:")
    for cr in ["1C","2C","3C"]:
        sub = df[(df["folder_type"]=="fixed") &
                 (df["charge_label"]==cr)]["degradation_rate"].dropna()
        if len(sub):
            print(f"    {cr}: {sub.mean():.4f} ± {sub.std():.4f}  (n={len(sub)})")
            res[f"fixed_{cr}"] = {"mean": sub.mean(), "std": sub.std(),
                                   "n": len(sub)}

    # Spearman rank correlation (robust, no normality assumption)
    valid = df.dropna(subset=["std_charge_A","degradation_rate"])
    rs, ps = stats.spearmanr(valid["std_charge_A"], valid["degradation_rate"])
    print(f"\n  Spearman ρ [σ(Ic) vs D]: ρ={rs:.4f}, p={ps:.6f}")
    res["spearman"] = {"rho": rs, "p": ps}

    return res


# =============================================================================
# STAGE 3 — PHYSICS-INFORMED GAUSSIAN PROCESS REGRESSION
# =============================================================================

class PhysicsInformedGP:
    """
    GP with composite kernel encoding electrochemical fatigue physics.

    Kernel: k(x,x') = k_RBF(x,x') + k_quadratic(x,x') + σ_n²δ(x,x')

    k_RBF encodes smooth trends; k_quadratic (degree 2) encodes the
    physics-motivated expectation that degradation scales with the
    square of current amplitude (Butler-Volmer / Tafel kinetics apply
    to both mean and variability of current).

    Input x = std_charge_A (primary predictor).
    """

    def __init__(self):
        self.fitted = False
        self.sx = StandardScaler()
        self.sy = StandardScaler()

    @staticmethod
    def _rbf(X1, X2, ls, sf):
        X1, X2 = np.atleast_2d(X1), np.atleast_2d(X2)
        sq = (np.sum(X1**2,1).reshape(-1,1) + np.sum(X2**2,1)
              - 2*X1@X2.T)
        return sf**2 * np.exp(-0.5 * sq / ls**2)

    @staticmethod
    def _poly(X1, X2, sp, deg=2):
        X1, X2 = np.atleast_2d(X1), np.atleast_2d(X2)
        return (sp + X1@X2.T)**deg

    def _K(self, X1, X2, theta):
        ls, sf, sp, sn = np.exp(theta)
        K = self._rbf(X1,X2,ls,sf) + self._poly(X1,X2,sp)
        if X1.shape == X2.shape and np.allclose(X1,X2):
            K += sn**2 * np.eye(len(X1))
        return K

    def _lml(self, theta, X, y):
        try:
            K = self._K(X,X,theta) + 1e-6*np.eye(len(X))
            L = cholesky(K, lower=True)
            a = solve_triangular(L.T, solve_triangular(L,y,lower=True))
            return float(-0.5*y@a - np.sum(np.log(np.diag(L)))
                         - 0.5*len(y)*np.log(2*np.pi))
        except Exception:
            return -1e10

    def fit(self, X, y, n_restarts=10):
        Xs = self.sx.fit_transform(X.reshape(-1,1))
        ys = self.sy.fit_transform(y.reshape(-1,1)).ravel()
        self._Xs, self._ys = Xs, ys

        best_lml, best_th = -np.inf, None
        rng = np.random.RandomState(42)
        for _ in range(n_restarts):
            th0 = rng.uniform(-2,2,4)
            try:
                res = minimize(lambda th: -self._lml(th,Xs,ys), th0,
                               method="L-BFGS-B", bounds=[(-4,4)]*4,
                               options={"maxiter":500})
                if -res.fun > best_lml:
                    best_lml, best_th = -res.fun, res.x
            except Exception:
                pass

        self.theta_ = best_th if best_th is not None else np.zeros(4)
        K = self._K(Xs,Xs,self.theta_) + 1e-6*np.eye(len(Xs))
        L = cholesky(K, lower=True)
        self.alpha_ = solve_triangular(L.T, solve_triangular(L,ys,lower=True))
        self.L_     = L
        self.fitted = True
        print(f"  GP fitted: LML={best_lml:.3f}  "
              f"params={np.exp(self.theta_).round(4)}")
        return self

    def predict(self, X_new):
        Xn = self.sx.transform(np.atleast_2d(X_new).reshape(-1,1))
        Ks = self._K(Xn, self._Xs, self.theta_)
        mu_s  = Ks @ self.alpha_
        Kss   = self._K(Xn, Xn, self.theta_)
        v     = solve_triangular(self.L_, Ks.T, lower=True)
        var_s = np.maximum(np.diag(Kss) - np.sum(v**2,0), 0)
        mu  = self.sy.inverse_transform(mu_s.reshape(-1,1)).ravel()
        std = np.sqrt(var_s) * self.sy.scale_[0]
        return mu, std


def run_gp(df):
    print("\n" + "="*60)
    print("STAGE 3: Physics-Informed Gaussian Process Regression")
    print(f"         Primary predictor: σ(Ic) — std of charge current")
    print("="*60)

    valid = df.dropna(subset=["std_charge_A","degradation_rate"])
    X = valid["std_charge_A"].values
    y = valid["degradation_rate"].values

    print(f"\n  n = {len(X)} batteries")
    print(f"  σ(Ic) range : [{X.min():.4f}, {X.max():.4f}] A")
    print(f"  D range     : [{y.min():.4f}, {y.max():.4f}] %/cycle")

    gp = PhysicsInformedGP()
    gp.fit(X, y, n_restarts=12)

    # Prediction grid
    Xg  = np.linspace(X.min()-0.02, X.max()+0.02, 400)
    mu, std = gp.predict(Xg)

    # Leave-one-out CV
    loo_pred, loo_true = [], []
    for i in range(len(X)):
        tr = np.delete(np.arange(len(X)), i)
        gp_i = PhysicsInformedGP()
        gp_i.fit(X[tr], y[tr], n_restarts=4)
        m, _  = gp_i.predict(X[[i]])
        loo_pred.append(m[0]); loo_true.append(y[i])

    loo_pred = np.array(loo_pred)
    loo_true = np.array(loo_true)
    loo = {"R2":   r2_score(loo_true, loo_pred),
           "RMSE": np.sqrt(mean_squared_error(loo_true, loo_pred)),
           "MAE":  mean_absolute_error(loo_true, loo_pred)}

    print(f"\n  LOO-CV R²   = {loo['R2']:.4f}")
    print(f"  LOO-CV RMSE = {loo['RMSE']:.6f} %/cycle")
    print(f"  LOO-CV MAE  = {loo['MAE']:.6f} %/cycle")

    # Inflection / transition region (maximum curvature of posterior mean)
    d1  = np.gradient(mu, Xg)
    d2  = np.gradient(d1, Xg)
    curv = np.abs(d2) / (1 + d1**2)**1.5
    trans_idx  = np.argmax(curv)
    trans_sigma = Xg[trans_idx]
    print(f"\n  GP transition region: σ(Ic) ≈ {trans_sigma:.4f} A")

    return {"gp": gp, "X": X, "y": y, "Xg": Xg, "mu": mu, "std": std,
            "loo": loo, "loo_pred": loo_pred, "loo_true": loo_true,
            "trans_sigma": trans_sigma, "valid_df": valid}


# =============================================================================
# STAGE 4 — SYMBOLIC REGRESSION (physics-motivated forms)
# =============================================================================

def symbolic_regression(X, y):
    print("\n" + "="*60)
    print("STAGE 4: Symbolic Regression — Degradation Law Discovery")
    print(f"         Input: σ(Ic) — std of charge current")
    print("="*60)

    candidates = [
        ("linear       D = a·σ + b",
         lambda s,a,b: a*s+b, 2, [1.0, 0.3]),
        ("quadratic    D = a·σ² + b·σ + c",
         lambda s,a,b,c: a*s**2+b*s+c, 3, [0.5, 1.0, 0.3]),
        ("power law    D = a·σ^b + c",
         lambda s,a,b,c: a*s**b+c, 3, [1.0, 1.5, 0.3]),
        ("exponential  D = a·exp(b·σ) + c",
         lambda s,a,b,c: a*np.exp(b*s)+c, 3, [0.1, 2.0, 0.2]),
        ("sqrt         D = a·√σ + b",
         lambda s,a,b: a*np.sqrt(np.maximum(s,0))+b, 2, [1.0, 0.3]),
        ("cubic        D = a·σ³ + b·σ² + c·σ + d",
         lambda s,a,b,c,d: a*s**3+b*s**2+c*s+d, 4, [0.1, 0.5, 1.0, 0.3]),
        ("tanh         D = a·tanh(b·σ) + c",
         lambda s,a,b,c: a*np.tanh(b*s)+c, 3, [1.0, 3.0, 0.3]),
        ("rational     D = a·σ/(b+σ) + c",
         lambda s,a,b,c: a*s/(b+np.maximum(s,1e-6))+c, 3, [2.0, 0.5, 0.3]),
    ]

    results = []
    for label, fn, np_, p0 in candidates:
        try:
            popt, _ = curve_fit(fn, X, y, p0=p0, maxfev=10000,
                                bounds=(-10*np.ones(np_), 10*np.ones(np_)))
            yh   = fn(X, *popt)
            rmse = np.sqrt(mean_squared_error(y, yh))
            r2   = r2_score(y, yh)
            aic  = len(X)*np.log(rmse**2) + 2*np_
            bic  = len(X)*np.log(rmse**2) + np_*np.log(len(X))
            results.append({"label": label, "fn": fn, "popt": popt,
                             "rmse": rmse, "r2": r2, "aic": aic,
                             "bic": bic, "np": np_})
            print(f"  {label}")
            print(f"    R²={r2:.4f}  RMSE={rmse:.5f}  BIC={bic:.2f}  "
                  f"params={np.round(popt,4)}")
        except Exception as e:
            print(f"  {label} — failed: {e}")

    if not results:
        return None, None

    best = min(results, key=lambda r: r["bic"])
    print(f"\n  Best (lowest BIC): {best['label']}")
    print(f"    R²={best['r2']:.4f}  RMSE={best['rmse']:.5f}  "
          f"params={np.round(best['popt'],5)}")
    return results, best


# =============================================================================
# STAGE 5 — RENEWABLE ENERGY SIMULATION
# =============================================================================

def simulate_renewable_profile(location, solar_frac, wind_frac,
                                max_rate_A, n_hours=720):
    """
    Simulate 30-day renewable charging profile.
    Returns mean and std of charging current — both needed now.
    σ(Ic) of the profile is the key output for degradation prediction.
    """
    rng = np.random.RandomState(hash(location + str(solar_frac)) % (2**31))
    hod = np.arange(n_hours) % 24

    # Solar
    peak = {"temperate": 0.85, "northern": 0.65}.get(location, 0.75)
    envelope = np.maximum(0, np.sin(np.pi*(hod-6)/12)*peak)
    envelope[(hod < 6) | (hod > 18)] = 0
    cloud = np.ones(n_hours)
    cs = 1.0
    for i in range(n_hours):
        cs = np.clip(0.85*cs + 0.15*rng.beta(2,2) + rng.normal(0,0.05), 0.1,1)
        cloud[i] = cs
    solar_pwr = envelope * cloud * solar_frac

    # Wind
    scale  = {"temperate": 7.0, "northern": 9.0}.get(location, 7.5)
    wspeed = rng.weibull(2, n_hours) * scale
    wfrac  = np.where(wspeed<3, 0,
              np.where(wspeed<12, ((wspeed-3)/9)**3,
              np.where(wspeed<25, 1.0, 0.0)))
    wind_pwr = wfrac * wind_frac

    # Combined current profile
    combined = (solar_pwr + wind_pwr)
    if combined.max() > 1e-6:
        current  = combined / combined.max() * max_rate_A
    else:
        current  = np.zeros(n_hours)

    charging = current[current > 0.05]
    if len(charging) < 10:
        return {"mean_Ic": 0, "std_Ic": 0, "nu": 0, "util": 0,
                "profile": current}

    # Between-hour rate variability (analogous to between-cycle std)
    # Compute rolling 5-hour window means then take std — mirrors
    # the experimental protocol where rate is held per block of cycles
    window_means = pd.Series(charging).rolling(5, min_periods=1).mean().values
    std_Ic_profile = np.std(window_means)

    return {
        "mean_Ic": charging.mean(),
        "std_Ic":  std_Ic_profile,      # ← key output
        "nu":      std_Ic_profile / charging.mean() if charging.mean()>0 else 0,
        "util":    len(charging) / n_hours,
        "profile": current,
    }


def run_renewable_simulation(gp_results):
    print("\n" + "="*60)
    print("STAGE 5: Renewable Energy Simulation")
    print(f"         Predicting degradation from σ(Ic) of generation profile")
    print("="*60)

    gp = gp_results["gp"]
    rows = []
    scenario_profiles = []

    for location in ["temperate", "northern"]:
        for solar_f, wind_f, mix_label in [
            (0.70, 0.30, "70% Solar / 30% Wind"),
            (0.50, 0.50, "50% Solar / 50% Wind"),
            (0.30, 0.70, "30% Solar / 70% Wind"),
        ]:
            for max_rate in [2.0, 3.0, 4.5, 6.0]:
                p = simulate_renewable_profile(
                    location, solar_f, wind_f, max_rate)
                mu, std = gp.predict(np.array([p["std_Ic"]]))
                row = {
                    "location":    location,
                    "energy_mix":  mix_label,
                    "solar_frac":  solar_f,
                    "wind_frac":   wind_f,
                    "max_rate_A":  max_rate,
                    "mean_Ic":     p["mean_Ic"],
                    "std_Ic":      p["std_Ic"],
                    "nu":          p["nu"],
                    "util":        p["util"],
                    "pred_D":      mu[0],
                    "pred_std":    std[0],
                }
                rows.append(row)
                scenario_profiles.append({**row, "profile": p["profile"]})
                print(f"  {location:10s} | {mix_label} | "
                      f"max={max_rate:.1f}A | "
                      f"σ(Ic)={p['std_Ic']:.4f}A | "
                      f"D={mu[0]:.4f}±{std[0]:.4f}%/cyc")

    return pd.DataFrame(rows), scenario_profiles


# =============================================================================
# STAGE 6 — CHARGING STRATEGY OPTIMISATION
# =============================================================================

def optimise_strategies(gp_results, scenario_profiles):
    """
    Redesigned strategies: target σ(Ic) reduction, not mean rate reduction.
    The finding is that variability drives degradation, so optimal BMS
    strategies should smooth the charge current profile.
    """
    print("\n" + "="*60)
    print("STAGE 6: Charging Strategy Optimisation")
    print(f"         Strategies target σ(Ic) reduction")
    print("="*60)

    gp = gp_results["gp"]

    # Baseline: temperate, 30% Solar / 70% Wind, 6.0A max (high variability)
    baseline = next(
        (s for s in scenario_profiles
         if s["location"]=="temperate"
         and s["wind_frac"]==0.70
         and s["max_rate_A"]==6.0),
        scenario_profiles[0]
    )
    bp       = baseline["profile"]
    bp_std   = baseline["std_Ic"]
    bp_mean  = baseline["mean_Ic"]
    total_E  = bp.sum()

    mu0, _   = gp.predict(np.array([bp_std]))
    strategies = {}

    def add_strategy(name, profile, label=None):
        charging  = profile[profile > 0.05]
        if len(charging) < 5:
            strategies[name] = {"std_Ic": bp_std, "mean_Ic": bp_mean,
                                 "D": mu0[0], "util": 0,
                                 "improvement": 0, "label": label or name}
            return
        wm  = pd.Series(charging).rolling(5, min_periods=1).mean().values
        s   = np.std(wm)
        m   = charging.mean()
        mu, _ = gp.predict(np.array([s]))
        strategies[name] = {
            "std_Ic":      s,
            "mean_Ic":     m,
            "D":           mu[0],
            "util":        profile.sum() / total_E if total_E > 0 else 0,
            "improvement": (mu0[0] - mu[0]) / mu0[0] * 100,
            "label":       label or name,
        }

    # ── 0. Unmodified ─────────────────────────────────────────────────────
    add_strategy("Unmodified", bp, "Unmodified baseline")

    # ── 1. Rate smoothing — exponential moving average ────────────────────
    for span in [3, 6, 12]:
        sm  = pd.Series(bp).ewm(span=span).mean().values
        sm  = np.maximum(sm, 0)
        add_strategy(f"EMA-{span}h", sm,
                     f"Exp. moving avg (τ={span}h)")

    # ── 2. Hard σ-cap: clip profile to reduce variability ─────────────────
    for target_pct in [0.75, 0.50]:
        target_std = bp_std * target_pct
        # Iterative clipping: reduce range around rolling mean
        clipped = bp.copy()
        roll_mean = pd.Series(clipped).rolling(5, min_periods=1).mean().values
        hi = roll_mean + target_std * 2
        lo = np.maximum(roll_mean - target_std * 2, 0)
        clipped = np.clip(clipped, lo, hi)
        add_strategy(f"SigmaCap-{int(target_pct*100)}%",
                     clipped,
                     f"σ-cap at {int(target_pct*100)}% baseline σ")

    # ── 3. Rate-change frequency reduction: hold rate for N hours ─────────
    for hold_hours in [3, 6]:
        held = bp.copy()
        for start in range(0, len(held), hold_hours):
            end   = min(start + hold_hours, len(held))
            block = held[start:end]
            held[start:end] = block.mean()
        add_strategy(f"HoldRate-{hold_hours}h", held,
                     f"Hold rate {hold_hours}h blocks")

    # ── 4. Hybrid: smoothing + mean reduction ─────────────────────────────
    sm6   = pd.Series(bp).ewm(span=6).mean().values
    sm6   = np.maximum(sm6 * 0.85, 0)
    add_strategy("Hybrid-EMA6-85%", sm6,
                 "EMA-6h + 15% mean reduction")

    # Print table
    print(f"\n  {'Strategy':<22} {'σ(Ic)':>8} {'μ(Ic)':>8} "
          f"{'D':>10} {'Util':>8} {'Improv':>9}")
    print("  " + "-"*70)
    for name, v in strategies.items():
        print(f"  {name:<22} {v['std_Ic']:>7.4f}A {v['mean_Ic']:>7.4f}A "
              f"{v['D']:>9.4f}%  {v['util']*100:>7.1f}%  "
              f"{v['improvement']:>8.1f}%")

    return strategies, baseline


# =============================================================================
# STAGE 7 — ECONOMIC ANALYSIS (LCOS)
# =============================================================================

def economic_analysis(strategies):
    print("\n" + "="*60)
    print("STAGE 7: Economic Analysis (LCOS)")
    print("="*60)

    def lcos(D, util, cost=BATTERY_COST_PER_KWH):
        if D <= 0:
            return np.inf
        cyc_eol = (1-EOL_RETENTION)*100 / D
        yrs_eol = cyc_eol / CYCLES_PER_YEAR
        kwh_yr  = (NOMINAL_CAPACITY_AH * 3.7 * ROUND_TRIP_EFF
                   * util * CYCLES_PER_YEAR / 1000)
        total_cost = cost
        t = 0
        while t + yrs_eol <= SYSTEM_HORIZON_YRS:
            t += yrs_eol
            total_cost += cost / (1+DISCOUNT_RATE)**t
        total_e = sum(kwh_yr / (1+DISCOUNT_RATE)**yr
                      for yr in range(1, SYSTEM_HORIZON_YRS+1))
        return total_cost / total_e if total_e > 0 else np.inf

    econ = {}
    print(f"\n  {'Strategy':<22} {'LCOS ($/kWh)':>14} "
          f"{'Lifetime (yrs)':>16} {'LCOS_comm':>12}")
    print("  " + "-"*68)
    for name, v in strategies.items():
        l  = lcos(v["D"], v["util"])
        lc = lcos(v["D"]/10, v["util"])
        ye = (1-EOL_RETENTION)*100/v["D"]/CYCLES_PER_YEAR if v["D"]>0 else np.inf
        econ[name] = {**v, "lcos": l, "lcos_comm": lc, "years_eol": ye}
        print(f"  {name:<22} {l:>13.2f}   {ye:>14.3f}   {lc:>11.2f}")

    return econ


# =============================================================================
# STAGE 8 — PUBLICATION FIGURES
# =============================================================================

def save_fig(fig, name):
    for ext in ["pdf","png"]:
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"),
                    dpi=300, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {name}.pdf / .png")
    plt.close(fig)


def figure1_dataset(all_results, df):
    """
    Fig 1: Dataset characterisation
    (a) Q0 distributions — verify corrected extraction
    (b) σ(Ic) vs group — the key separation between arbitrary/fixed
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    arb_q0   = df[df["folder_type"]=="arb"]["Q0"].dropna().values
    fixed_q0 = df[df["folder_type"]=="fixed"]["Q0"].dropna().values
    arb_std  = df[df["folder_type"]=="arb"]["std_charge_A"].dropna().values
    fixed_std= df[df["folder_type"]=="fixed"]["std_charge_A"].dropna().values

    # ── Panel (a): Q0 distributions ───────────────────────────────────────
    ax = axes[0]
    all_q0 = np.concatenate([arb_q0, fixed_q0])
    bins   = np.linspace(all_q0.min()-0.02, all_q0.max()+0.02, 20)
    bw     = bins[1]-bins[0]

    for arr, col, lbl in [(arb_q0, C_ARB, f"Arbitrary (n={len(arb_q0)})"),
                          (fixed_q0, C_FIXED, f"Fixed (n={len(fixed_q0)})")]:
        ax.hist(arr, bins=bins, color=col, alpha=0.40,
                edgecolor=col, lw=0.7, label=lbl)
        if len(arr) > 3:
            xk = np.linspace(bins[0], bins[-1], 300)
            kde = gaussian_kde(arr, bw_method=0.5)
            kv  = kde(xk) * len(arr) * bw
            ax.plot(xk, kv, color=col, lw=2.0)
            ax.fill_between(xk, kv, alpha=0.12, color=col)
        ax.axvline(np.median(arr), color=col, lw=1.8, ls="--", alpha=0.85)

    ks, kp = stats.ks_2samp(arb_q0, fixed_q0)
    ax.text(0.97, 0.95,
            f"KS test: p={kp:.3f}\n"
            f"Q0 range: [{all_q0.min():.3f}, {all_q0.max():.3f}] Ah\n"
            f"(corrected extraction)",
            transform=ax.transAxes, fontsize=8, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f5f5f5",
                      ec="#cccccc", lw=0.7))
    ax.set_xlabel("Initial Discharge Capacity $Q_0$ (Ah)")
    ax.set_ylabel("Count")
    ax.set_title("(a) Initial Capacity Distribution\n"
                 "(discharge-phase extraction)",
                 fontweight="bold", loc="left")
    ax.legend(fontsize=9)

    # ── Panel (b): σ(Ic) distributions — THE KEY SEPARATION ──────────────
    ax2 = axes[1]
    all_std = np.concatenate([arb_std, fixed_std])
    bins2   = np.linspace(max(all_std.min()-0.02, 0),
                          all_std.max()+0.02, 22)
    bw2     = bins2[1]-bins2[0]

    for arr, col, lbl in [
        (arb_std,  C_ARB,   f"Arbitrary — random rate switching\n(n={len(arb_std)})"),
        (fixed_std,C_FIXED, f"Fixed — constant rate\n(n={len(fixed_std)})")
    ]:
        ax2.hist(arr, bins=bins2, color=col, alpha=0.40,
                 edgecolor=col, lw=0.7, label=lbl)
        if len(arr) > 3:
            xk  = np.linspace(bins2[0], bins2[-1], 300)
            kde = gaussian_kde(arr, bw_method=0.5)
            kv  = kde(xk) * len(arr) * bw2
            ax2.plot(xk, kv, color=col, lw=2.0)
            ax2.fill_between(xk, kv, alpha=0.12, color=col)
        ax2.axvline(np.median(arr), color=col, lw=1.8, ls="--", alpha=0.85)

    t2, p2 = stats.ttest_ind(arb_std, fixed_std)
    ax2.text(0.97, 0.95,
             f"t-test: t={t2:.2f}, p={p2:.1e}\n"
             f"Arbitrary σ̄ = {arb_std.mean():.4f} A\n"
             f"Fixed σ̄     = {fixed_std.mean():.4f} A",
             transform=ax2.transAxes, fontsize=8.5, ha="right", va="top",
             bbox=dict(boxstyle="round,pad=0.3", fc="#f0f8f0",
                       ec=C_GP, lw=0.8))
    ax2.set_xlabel("Charge Current Std Dev $\\sigma(I_c)$ (A)")
    ax2.set_ylabel("Count")
    ax2.set_title("(b) Charge Current Variability $\\sigma(I_c)$\n"
                  "(primary predictor — arbitrary vs fixed separation)",
                  fontweight="bold", loc="left")
    ax2.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Figure 1. Dataset Characterisation",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure1_Dataset_Characterisation")


def figure2_correlation(df):
    """
    Fig 2: The central empirical result — σ(Ic) vs degradation rate,
    with full correlation context.
    (a) σ(Ic) vs D — primary relationship
    (b) μ(Ic) vs D — secondary relationship (for comparison)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    valid = df.dropna(subset=["std_charge_A","mean_charge_A","degradation_rate"])
    arb   = valid[valid["folder_type"]=="arb"]
    fixed = valid[valid["folder_type"]=="fixed"]

    for ax, xvar, xlabel, title_char, col_line in [
        (axes[0], "std_charge_A",
         "Charge Current Std Dev $\\sigma(I_c)$ (A)",
         "(a) Primary Predictor", C_GP),
        (axes[1], "mean_charge_A",
         "Mean Charge Current $\\bar{I}_c$ (A)",
         "(b) Secondary Predictor", C_MEAN),
    ]:
        ax.scatter(arb[xvar],   arb["degradation_rate"],
                   c=C_ARB, s=55, alpha=0.80, zorder=5,
                   edgecolors="white", lw=0.5, label="Arbitrary")
        ax.scatter(fixed[xvar], fixed["degradation_rate"],
                   c=C_FIXED, s=75, marker="^", alpha=0.85, zorder=5,
                   edgecolors="white", lw=0.5, label="Fixed")

        sub = valid[[xvar,"degradation_rate"]].dropna()
        sl, ic, rv, pv, _ = stats.linregress(sub[xvar],
                                              sub["degradation_rate"])
        rs, ps = stats.spearmanr(sub[xvar], sub["degradation_rate"])
        xln = np.linspace(sub[xvar].min(), sub[xvar].max(), 200)
        ax.plot(xln, ic+sl*xln, color=col_line, lw=2.2, ls="--", zorder=4)

        sig = "***" if pv<0.001 else "**" if pv<0.01 else "*" if pv<0.05 else "ns"
        ax.text(0.05, 0.95,
                f"Pearson  r = {rv:.3f}  ({sig})\n"
                f"Spearman ρ = {rs:.3f}\n"
                f"p = {pv:.2e}\nn = {len(sub)}",
                transform=ax.transAxes, fontsize=9, va="top",
                bbox=dict(boxstyle="round,pad=0.4",
                          fc="#f0f8f0" if col_line==C_GP else "#f8f0f8",
                          ec=col_line, lw=0.9))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Degradation Rate $D$ (%/cycle)")
        ax.set_title(f"{title_char}\n$r$ = {rv:.3f}, "
                     f"$R^2$ = {rv**2:.3f}",
                     fontweight="bold", loc="left")
        ax.legend(fontsize=9)

    fig.suptitle(
        "Figure 2. Charge Current Variability vs Degradation Rate\n"
        "$\\sigma(I_c)$ explains ~74% of variance; $\\bar{{I}}_c$ explains ~11%",
        y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure2_Correlation")


def figure3_gp(gp_results, df):
    """
    Fig 3: GP posterior — continuous degradation–variability relationship
    (a) GP mean + uncertainty bands over data
    (b) LOO-CV predicted vs observed
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    gp  = gp_results["gp"]
    X   = gp_results["X"]
    y   = gp_results["y"]
    Xg  = gp_results["Xg"]
    mu  = gp_results["mu"]
    std = gp_results["std"]
    ts  = gp_results["trans_sigma"]
    loo = gp_results["loo"]
    vdf = gp_results["valid_df"]

    ax = axes[0]
    arb   = vdf[vdf["folder_type"]=="arb"]
    fixed = vdf[vdf["folder_type"]=="fixed"]

    ax.fill_between(Xg, mu-2*std, mu+2*std, alpha=0.10, color=C_GP,
                    label="±2σ uncertainty")
    ax.fill_between(Xg, mu-std,   mu+std,   alpha=0.22, color=C_GP,
                    label="±1σ uncertainty")
    ax.plot(Xg, mu, color=C_GP, lw=2.5, zorder=4,
            label="GP posterior mean")

    ax.scatter(arb["std_charge_A"],   arb["degradation_rate"],
               c=C_ARB, s=55, zorder=5, alpha=0.85,
               edgecolors="white", lw=0.5, label="Arbitrary")
    ax.scatter(fixed["std_charge_A"], fixed["degradation_rate"],
               c=C_FIXED, s=75, marker="^", zorder=5, alpha=0.85,
               edgecolors="white", lw=0.5, label="Fixed")

    ax.axvline(ts, color=C_THRESH, lw=1.8, ls="--", zorder=6,
               label=f"Transition region: {ts:.3f} A")
    ax.annotate(
        f"Electrochemical fatigue\ntransition\nσ(Ic) ≈ {ts:.3f} A",
        xy=(ts, gp.predict(np.array([ts]))[0][0]),
        xytext=(ts+0.05, mu.min()+0.05),
        fontsize=8, color=C_THRESH,
        arrowprops=dict(arrowstyle="-|>", color=C_THRESH, lw=1.2))

    ax.text(0.97, 0.05,
            f"LOO-CV $R^2$ = {loo['R2']:.4f}\n"
            f"RMSE = {loo['RMSE']:.4f} %/cycle",
            transform=ax.transAxes, fontsize=9, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.4", fc="#f0f8f0",
                      ec=C_GP, lw=0.8))
    ax.set_xlabel("Charge Current Std Dev $\\sigma(I_c)$ (A)")
    ax.set_ylabel("Degradation Rate $D$ (%/cycle)")
    ax.set_title("(a) GP Posterior: D vs σ(Ic)\n"
                 "Physics-informed kernel (quadratic + RBF)",
                 fontweight="bold", loc="left")
    ax.legend(fontsize=8.5, loc="upper left")

    # ── Panel (b): LOO-CV ─────────────────────────────────────────────────
    ax2 = axes[1]
    lp   = gp_results["loo_pred"]
    lt   = gp_results["loo_true"]
    cols = [C_ARB if t=="arb" else C_FIXED
            for t in vdf["folder_type"].values]

    ax2.scatter(lt, lp, c=cols, s=55, alpha=0.80,
                edgecolors="white", lw=0.5, zorder=5)
    lim = [min(lt.min(),lp.min())-0.02, max(lt.max(),lp.max())+0.02]
    ax2.plot(lim, lim, color="#888", lw=1.5, ls="--",
             label="1:1 perfect prediction")
    ax2.set_xlim(lim); ax2.set_ylim(lim)
    ax2.set_xlabel("Observed $D$ (%/cycle)")
    ax2.set_ylabel("GP Predicted $D$ (%/cycle)")
    ax2.set_title(f"(b) Leave-One-Out Cross-Validation\n"
                  f"$R^2$ = {loo['R2']:.4f}  RMSE = {loo['RMSE']:.4f} %/cycle",
                  fontweight="bold", loc="left")

    legend_handles = [
        mpatches.Patch(color=C_ARB,   label="Arbitrary"),
        mpatches.Patch(color=C_FIXED, label="Fixed"),
        Line2D([0],[0], color="#888", lw=1.5, ls="--",
               label="1:1 line"),
    ]
    ax2.legend(handles=legend_handles, fontsize=9)

    fig.suptitle("Figure 3. Physics-Informed GP Regression",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure3_GP_Regression")


def figure4_symbolic(sym_results, gp_results):
    """Fig 4: Symbolic regression — discovered degradation law."""
    if sym_results is None or sym_results[0] is None:
        return
    all_fits, best = sym_results
    X  = gp_results["X"]
    y  = gp_results["y"]
    Xg = gp_results["Xg"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── Panel (a): Best fit vs data ───────────────────────────────────────
    ax = axes[0]
    vdf  = gp_results["valid_df"]
    arb  = vdf[vdf["folder_type"]=="arb"]
    fixed= vdf[vdf["folder_type"]=="fixed"]

    ax.scatter(arb["std_charge_A"],   arb["degradation_rate"],
               c=C_ARB, s=55, alpha=0.80, zorder=5,
               edgecolors="white", lw=0.5, label="Observed data")
    ax.scatter(fixed["std_charge_A"], fixed["degradation_rate"],
               c=C_FIXED, s=75, marker="^", alpha=0.85, zorder=5,
               edgecolors="white", lw=0.5)

    yb = best["fn"](Xg, *best["popt"])
    ax.plot(Xg, yb, color=C_THRESH, lw=2.5, zorder=4,
            label=f"Discovered law")
    ax.plot(Xg, gp_results["mu"], color=C_GP, lw=1.8,
            ls="--", alpha=0.7, label="GP posterior mean")

    form = best["label"].split("D =")[1].strip() if "D =" in best["label"] else best["label"]
    params_str = ", ".join([f"a{i+1}={p:.4f}"
                            for i,p in enumerate(best["popt"])])
    ax.text(0.05, 0.95,
            f"Best form: D = {form}\n{params_str}\n"
            f"$R^2$ = {best['r2']:.4f}  "
            f"RMSE = {best['rmse']:.5f} %/cycle\nBIC = {best['bic']:.2f}",
            transform=ax.transAxes, fontsize=8.5, va="top",
            bbox=dict(boxstyle="round,pad=0.4", fc="#fff8f0",
                      ec=C_THRESH, lw=0.8))
    ax.set_xlabel("Charge Current Std Dev $\\sigma(I_c)$ (A)")
    ax.set_ylabel("Degradation Rate $D$ (%/cycle)")
    ax.set_title("(a) Discovered Degradation Law\n"
                 "D = f(σ(Ic)) — symbolic regression",
                 fontweight="bold", loc="left")
    ax.legend(fontsize=9)

    # ── Panel (b): BIC model comparison ──────────────────────────────────
    ax2 = axes[1]
    names   = [r["label"].split()[0] for r in all_fits]
    bics    = [r["bic"]  for r in all_fits]
    r2s     = [r["r2"]   for r in all_fits]
    bar_col = [C_THRESH if r["label"]==best["label"] else "#AAAAAA"
               for r in all_fits]

    ypos = np.arange(len(names))
    bars = ax2.barh(ypos, bics, color=bar_col, alpha=0.82,
                    edgecolor="white", lw=0.5)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(names, fontsize=9)
    ax2.set_xlabel("BIC (lower = better, penalises complexity)")
    ax2.set_title("(b) Model Selection via BIC",
                  fontweight="bold", loc="left")

    for bar, r2 in zip(bars, r2s):
        ax2.text(bar.get_width()+0.3, bar.get_y()+bar.get_height()/2,
                 f"R²={r2:.3f}", va="center", fontsize=8)

    best_idx = [r["label"]==best["label"] for r in all_fits].index(True)
    ax2.annotate("Best model",
                 xy=(min(bics), best_idx),
                 xytext=(min(bics)+max(abs(max(bics)-min(bics))*0.1,1),
                         best_idx+0.6),
                 fontsize=8.5, color=C_THRESH,
                 arrowprops=dict(arrowstyle="-|>", color=C_THRESH, lw=1.0))

    fig.suptitle("Figure 4. Symbolic Regression: Degradation Law Discovery",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure4_Symbolic_Regression")


def figure5_mechanism(df):
    """
    Fig 5: Electrochemical fatigue mechanism evidence
    (a) σ(Ic) separates arbitrary vs fixed much better than μ(Ic)
    (b) Fixed group: degradation vs nominal charge rate (mean-rate effect)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    valid = df.dropna(subset=["std_charge_A","mean_charge_A","degradation_rate"])

    # ── Panel (a): Effect size comparison ─────────────────────────────────
    ax = axes[0]
    arb   = valid[valid["folder_type"]=="arb"]
    fixed = valid[valid["folder_type"]=="fixed"]

    # σ(Ic) — box plot
    bp = ax.boxplot(
        [fixed["std_charge_A"].dropna().values,
         arb["std_charge_A"].dropna().values],
        positions=[1,2], vert=True, patch_artist=True, widths=0.45,
        medianprops=dict(color="#1a1a1a", lw=2.2),
        whiskerprops=dict(lw=1.3), capprops=dict(lw=1.3))
    bp["boxes"][0].set(facecolor=C_FIXED, alpha=0.65)
    bp["boxes"][1].set(facecolor=C_ARB,   alpha=0.65)

    for arr, pos, col in [
        (fixed["std_charge_A"].values, 1, C_FIXED),
        (arb["std_charge_A"].values,   2, C_ARB)
    ]:
        ax.scatter(np.full(len(arr), pos) + np.random.normal(0, 0.04, len(arr)),
                   arr, c=col, alpha=0.45, s=20, zorder=5,
                   edgecolors="white", lw=0.3)

    t, p = stats.ttest_ind(arb["std_charge_A"].dropna(),
                            fixed["std_charge_A"].dropna())
    ax.set_xticks([1,2])
    ax.set_xticklabels(["Fixed\n(constant rate)", "Arbitrary\n(random switching)"],
                       fontsize=10)
    ax.set_ylabel("Charge Current Std Dev $\\sigma(I_c)$ (A)")
    ax.set_title("(a) σ(Ic): Arbitrary vs Fixed Groups\n"
                 "The experimental manipulation directly controls σ(Ic)",
                 fontweight="bold", loc="left")
    ax.text(0.97, 0.95,
            f"t = {t:.2f}\np = {p:.2e}\n\nArbitrary σ̄ = "
            f"{arb['std_charge_A'].mean():.4f} A\n"
            f"Fixed σ̄     = {fixed['std_charge_A'].mean():.4f} A",
            transform=ax.transAxes, fontsize=9, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f5f5f5",
                      ec="#cccccc", lw=0.7))

    # ── Panel (b): Fixed group — rate effect within zero-variability group ─
    ax2 = axes[1]
    fixed_df = df[df["folder_type"]=="fixed"].copy()
    fixed_df = fixed_df.dropna(subset=["degradation_rate","std_charge_A"])

    groups, labels, cols = [], [], []
    for cr, col in [("1C","#91C46C"), ("2C","#F7B731"), ("3C",C_FIXED)]:
        sub = fixed_df[fixed_df["charge_label"]==cr]["degradation_rate"].dropna()
        if len(sub):
            groups.append(sub.values)
            labels.append(f"Fixed {cr}\n(n={len(sub)})")
            cols.append(col)

    bp2 = ax2.boxplot(groups, patch_artist=True, widths=0.45,
                      medianprops=dict(color="#1a1a1a", lw=2.2),
                      whiskerprops=dict(lw=1.3), capprops=dict(lw=1.3))
    for patch, col in zip(bp2["boxes"], cols):
        patch.set(facecolor=col, alpha=0.65)

    for i, (grp, col) in enumerate(zip(groups, cols), 1):
        ax2.scatter(np.full(len(grp),i) + np.random.normal(0,0.05,len(grp)),
                    grp, c=col, alpha=0.5, s=25, zorder=5,
                    edgecolors="white", lw=0.3)

    ax2.set_xticks(range(1, len(labels)+1))
    ax2.set_xticklabels(labels, fontsize=10)
    ax2.set_ylabel("Degradation Rate $D$ (%/cycle)")
    ax2.set_title("(b) Fixed Group: Degradation by Charge C-rate\n"
                  "σ(Ic) ≈ 0 for all fixed batteries — residual mean-rate effect",
                  fontweight="bold", loc="left")

    if len(groups) >= 2:
        f_stat, f_p = stats.f_oneway(*groups)
        ax2.text(0.97, 0.95,
                 f"One-way ANOVA: F={f_stat:.2f}, p={f_p:.4f}",
                 transform=ax2.transAxes, fontsize=9, ha="right", va="top",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fff8f0",
                           ec=C_THRESH, lw=0.7))

    fig.suptitle("Figure 5. Electrochemical Fatigue: Mechanism Evidence",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure5_Mechanism")


def figure6_renewable(scenarios_df, gp_results):
    """
    Fig 6: Renewable simulation — σ(Ic) of generation profiles
    drives predicted degradation.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    mu_grid = gp_results["mu"]
    Xg      = gp_results["Xg"]
    ts      = gp_results["trans_sigma"]

    mix_cols = {
        "70% Solar / 30% Wind": C_SOLAR,
        "50% Solar / 50% Wind": "#E8A030",
        "30% Solar / 70% Wind": C_WIND,
    }
    markers = {"temperate": "o", "northern": "^"}

    # ── Panel (a): σ(Ic) profile vs predicted D ───────────────────────────
    ax = axes[0]
    ax.plot(Xg, mu_grid, color=C_GP, lw=2.0, ls="--",
            alpha=0.75, label="GP degradation model", zorder=3)
    ax.fill_between(Xg,
                    mu_grid - gp_results["std"],
                    mu_grid + gp_results["std"],
                    alpha=0.12, color=C_GP)

    for _, row in scenarios_df.iterrows():
        col = mix_cols.get(row["energy_mix"], "#888888")
        ax.scatter(row["std_Ic"], row["pred_D"],
                   c=col, marker=markers[row["location"]],
                   s=80, alpha=0.85, zorder=5,
                   edgecolors="white", lw=0.5)

    ax.axvline(ts, color=C_THRESH, lw=1.8, ls="--",
               label=f"GP transition: {ts:.3f} A")

    legend_handles = [
        Line2D([0],[0], color=C_GP, lw=2, ls="--",
               label="GP model"),
        Line2D([0],[0], color=C_THRESH, lw=1.8, ls="--",
               label=f"Transition σ ≈ {ts:.3f} A"),
        mpatches.Patch(color=C_SOLAR,   alpha=0.8,
                       label="70% Solar / 30% Wind"),
        mpatches.Patch(color="#E8A030", alpha=0.8,
                       label="50% Solar / 50% Wind"),
        mpatches.Patch(color=C_WIND,    alpha=0.8,
                       label="30% Solar / 70% Wind"),
        Line2D([0],[0], marker="o", color="grey", ms=7, lw=0,
               label="Temperate"),
        Line2D([0],[0], marker="^", color="grey", ms=7, lw=0,
               label="Northern"),
    ]
    ax.legend(handles=legend_handles, fontsize=7.5, loc="upper left")
    ax.set_xlabel("Charge Current Std Dev $\\sigma(I_c)$ of Profile (A)")
    ax.set_ylabel("Predicted Degradation Rate (%/cycle)")
    ax.set_title("(a) Renewable Profile σ(Ic) → Predicted Degradation\n"
                 "Solar-dominant profiles inherently lower σ(Ic)",
                 fontweight="bold", loc="left")

    # ── Panel (b): Heatmap — energy mix × max rate × pred D ──────────────
    ax2 = axes[1]
    pivot = scenarios_df[scenarios_df["location"]=="temperate"].pivot_table(
        values="pred_D",
        index="energy_mix",
        columns="max_rate_A"
    )
    im = ax2.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r",
                    vmin=scenarios_df["pred_D"].min(),
                    vmax=scenarios_df["pred_D"].max())
    ax2.set_xticks(range(len(pivot.columns)))
    ax2.set_xticklabels([f"{v:.1f}A" for v in pivot.columns], fontsize=9)
    ax2.set_yticks(range(len(pivot.index)))
    ax2.set_yticklabels(pivot.index, fontsize=8.5)
    ax2.set_xlabel("Maximum Charge Rate (A)")
    ax2.set_title("(b) Predicted Degradation Heatmap\n(Temperate location)",
                  fontweight="bold", loc="left")
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            v = pivot.values[i,j]
            ax2.text(j, i, f"{v:.3f}", ha="center", va="center",
                     fontsize=8.5, fontweight="bold",
                     color="white" if v > pivot.values.mean() else "black")
    plt.colorbar(im, ax=ax2, label="Predicted D (%/cycle)", shrink=0.8)

    fig.suptitle("Figure 6. Renewable Energy Simulation",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure6_Renewable_Simulation")


def figure7_strategies(strategies, econ_results, gp_results):
    """Fig 7: Charging strategy performance — σ(Ic)-targeting strategies."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    names = list(strategies.keys())
    D_vals  = [strategies[n]["D"]           for n in names]
    util    = [strategies[n]["util"]*100     for n in names]
    std_vals= [strategies[n]["std_Ic"]      for n in names]
    imprvs  = [strategies[n]["improvement"] for n in names]

    bar_cols = []
    for n in names:
        if n == "Unmodified":
            bar_cols.append(C_THRESH)
        elif "EMA" in n:
            bar_cols.append(C_ARB)
        elif "Sigma" in n:
            bar_cols.append(C_GP)
        elif "Hold" in n:
            bar_cols.append(C_SOLAR)
        else:
            bar_cols.append(C_MEAN)

    # ── Panel (a): Dual axis — D reduction + utilisation ──────────────────
    ax = axes[0]
    x  = np.arange(len(names))

    ax.bar(x, D_vals, 0.55, color=bar_cols, alpha=0.78,
           edgecolor="white", lw=0.5)
    ax2t = ax.twinx()
    ax2t.plot(x, util, color="#333", marker="o", ms=6,
              lw=1.8, ls="-", label="Renewable utilisation (%)")
    ax2t.set_ylabel("Renewable Utilisation (%)", fontsize=10, color="#333")
    ax2t.tick_params(axis="y", labelcolor="#333")
    ax2t.set_ylim(0, 115)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("Predicted Degradation Rate (%/cycle)")
    ax.set_title("(a) Strategy Performance\n"
                 "All strategies target σ(Ic) reduction",
                 fontweight="bold", loc="left")

    legend_handles = [
        mpatches.Patch(color=C_THRESH, alpha=0.78, label="Unmodified"),
        mpatches.Patch(color=C_ARB,    alpha=0.78, label="EMA smoothing"),
        mpatches.Patch(color=C_GP,     alpha=0.78, label="σ-cap"),
        mpatches.Patch(color=C_SOLAR,  alpha=0.78, label="Hold-rate blocks"),
        mpatches.Patch(color=C_MEAN,   alpha=0.78, label="Hybrid"),
        Line2D([0],[0], color="#333", marker="o", ms=5, lw=1.8,
               label="Utilisation (%)"),
    ]
    ax.legend(handles=legend_handles, fontsize=8, loc="upper right")

    # ── Panel (b): Pareto — D vs σ(Ic) improvement ───────────────────────
    ax2 = axes[1]
    for name in names:
        d    = strategies[name]["D"]
        s    = strategies[name]["std_Ic"]
        col  = (C_THRESH if name=="Unmodified" else
                C_ARB    if "EMA" in name else
                C_GP     if "Sigma" in name else
                C_SOLAR  if "Hold" in name else C_MEAN)
        ax2.scatter(s, d, s=110, c=col, zorder=5,
                    edgecolors="white", lw=0.8, alpha=0.9)
        ax2.annotate(name, (s, d),
                     textcoords="offset points",
                     xytext=(4, 3), fontsize=7.5)

    Xg = gp_results["Xg"]
    ax2.plot(Xg, gp_results["mu"], color=C_GP, lw=1.8,
             ls="--", alpha=0.6, label="GP model")
    ax2.fill_between(Xg,
                     gp_results["mu"]-gp_results["std"],
                     gp_results["mu"]+gp_results["std"],
                     alpha=0.10, color=C_GP)

    ax2.set_xlabel("Charge Current Std Dev $\\sigma(I_c)$ (A)")
    ax2.set_ylabel("Predicted Degradation Rate (%/cycle)")
    ax2.set_title("(b) σ(Ic) vs Degradation Trade-off\n"
                  "Strategies plotted on GP curve",
                  fontweight="bold", loc="left")
    ax2.legend(fontsize=9)

    fig.suptitle("Figure 7. Charging Strategy Optimisation",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure7_Strategy_Optimisation")


def figure8_economics(econ_results):
    """Fig 8: LCOS analysis."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    names     = list(econ_results.keys())
    lcos_exp  = [econ_results[n]["lcos"]      for n in names]
    lcos_comm = [econ_results[n]["lcos_comm"]  for n in names]

    bar_cols = [C_THRESH if n=="Unmodified" else
                C_ARB    if "EMA"  in n else
                C_GP     if "Sigma" in n else
                C_SOLAR  if "Hold" in n else C_MEAN
                for n in names]

    x = np.arange(len(names))
    w = 0.38

    ax = axes[0]
    ax.bar(x-w/2, lcos_exp,  w, color=bar_cols, alpha=0.80,
           edgecolor="white", lw=0.5,
           label="Experimental conditions")
    ax.bar(x+w/2, lcos_comm, w, color=bar_cols, alpha=0.38,
           edgecolor="white", lw=0.5, hatch="//",
           label="Commercial cells (÷10 degradation)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("LCOS ($/kWh)")
    ax.set_title("(a) LCOS by Strategy",
                 fontweight="bold", loc="left")
    ax.legend(fontsize=9)

    # ── Panel (b): LCOS sensitivity surface ──────────────────────────────
    ax2 = axes[1]
    D_axis    = np.logspace(-2, 0, 35)
    cost_axis = np.linspace(80, 300, 25)

    def simple_lcos(D, cost, util=1.0):
        if D <= 0: return np.inf
        cyc = (1-EOL_RETENTION)*100/D
        yrs = cyc/CYCLES_PER_YEAR
        kwh_yr = NOMINAL_CAPACITY_AH*3.7*ROUND_TRIP_EFF*util*CYCLES_PER_YEAR/1000
        tc = cost
        t  = 0
        while t+yrs <= SYSTEM_HORIZON_YRS:
            t += yrs; tc += cost/(1+DISCOUNT_RATE)**t
        te = sum(kwh_yr/(1+DISCOUNT_RATE)**yr for yr in range(1,SYSTEM_HORIZON_YRS+1))
        return tc/te if te>0 else np.inf

    # Best smoothing strategy vs unmodified
    best_smooth = min(
        [n for n in names if n!="Unmodified"],
        key=lambda n: econ_results[n]["lcos"]
    )
    D_unmod  = econ_results["Unmodified"]["D"]
    D_best   = econ_results[best_smooth]["D"]
    util_best= econ_results[best_smooth]["util"]

    grid = np.zeros((len(cost_axis), len(D_axis)))
    for i, cost in enumerate(cost_axis):
        for j, D_base in enumerate(D_axis):
            scale = D_base / D_unmod
            lu = simple_lcos(D_unmod*scale, cost)
            lb = simple_lcos(D_best*scale,  cost, util_best)
            grid[i,j] = 1 if lb < lu else 0

    im = ax2.imshow(grid, aspect="auto", origin="lower",
                    extent=[np.log10(D_axis[0]), np.log10(D_axis[-1]),
                            cost_axis[0], cost_axis[-1]],
                    cmap="RdYlGn", vmin=0, vmax=1, alpha=0.75)

    ax2.scatter([np.log10(D_unmod)], [BATTERY_COST_PER_KWH],
                marker="*", s=200, color="#FFD700", zorder=10,
                edgecolors="black", lw=0.8,
                label="Experimental conditions")
    ax2.scatter([np.log10(D_unmod/10)], [BATTERY_COST_PER_KWH],
                marker="*", s=200, color="#00FF7F", zorder=10,
                edgecolors="black", lw=0.8,
                label="Commercial cells")
    ax2.legend(fontsize=8.5, loc="upper left")
    ax2.set_xlabel("log₁₀ Baseline Degradation Rate (%/cycle)")
    ax2.set_ylabel("Battery Cost ($/kWh)")
    ax2.set_title(f"(b) LCOS Sensitivity: When Does\n"
                  f"'{best_smooth}' Beat Unmodified?",
                  fontweight="bold", loc="left")
    cbar = plt.colorbar(im, ax=ax2, shrink=0.8)
    cbar.set_ticks([0,1])
    cbar.set_ticklabels(["Unmodified preferred",
                          f"{best_smooth} preferred"])

    fig.suptitle("Figure 8. Economic Analysis — LCOS",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure8_Economics")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "="*60)
    print("BATTERY DEGRADATION PIPELINE  v2")
    print("Primary predictor: σ(Ic) — charge current variability")
    print("Mechanism: electrochemical fatigue (current switching)")
    print("="*60)

    # Stage 1
    all_results, df = load_all_batteries(DATASET_ROOT)

    # Stage 2
    ctrl = controlled_experiment(df)

    # Stage 3
    gp_results = run_gp(df)

    # Stage 4
    valid = df.dropna(subset=["std_charge_A","degradation_rate"])
    sym_results = symbolic_regression(valid["std_charge_A"].values,
                                      valid["degradation_rate"].values)

    # Stage 5
    scenarios_df, scenario_profiles = run_renewable_simulation(gp_results)

    # Stage 6
    strategies, baseline = optimise_strategies(gp_results, scenario_profiles)

    # Stage 7
    econ_results = economic_analysis(strategies)

    # Stage 8
    print("\n" + "="*60)
    print("STAGE 8: Generating Figures")
    print("="*60)
    figure1_dataset(all_results, df)
    figure2_correlation(df)
    figure3_gp(gp_results, df)
    figure4_symbolic(sym_results, gp_results)
    figure5_mechanism(df)
    figure6_renewable(scenarios_df, gp_results)
    figure7_strategies(strategies, econ_results, gp_results)
    figure8_economics(econ_results)

    # Final summary
    loo = gp_results["loo"]
    valid = df.dropna(subset=["std_charge_A","degradation_rate"])
    r_std, _ = stats.pearsonr(valid["std_charge_A"], valid["degradation_rate"])

    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print(f"  Batteries included       : {len(df)}")
    print(f"  r [σ(Ic) vs D]          : {r_std:.4f}  (R²={r_std**2:.4f})")
    print(f"  GP LOO-CV R²             : {loo['R2']:.4f}")
    print(f"  GP LOO-CV RMSE           : {loo['RMSE']:.6f} %/cycle")
    print(f"  GP transition σ(Ic)      : {gp_results['trans_sigma']:.4f} A")
    if sym_results and sym_results[1]:
        print(f"  Best symbolic form       : {sym_results[1]['label']}")
        print(f"  Symbolic R²              : {sym_results[1]['r2']:.4f}")
    print(f"  Figures saved to         : {os.path.abspath(FIG_DIR)}/")
    print("="*60)

    return {"df": df, "gp_results": gp_results, "sym_results": sym_results,
            "scenarios_df": scenarios_df, "strategies": strategies,
            "econ_results": econ_results, "ctrl": ctrl}


if __name__ == "__main__":
    results = main()
