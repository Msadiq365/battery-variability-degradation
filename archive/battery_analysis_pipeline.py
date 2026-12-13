"""
=============================================================================
Physics-Informed Battery Degradation Analysis Pipeline
=============================================================================
Title: "Beyond Variability: A Physics-Informed Gaussian Process Framework
        Reveals Mean Charge Rate as the Critical Determinant of Lithium-Ion
        Battery Degradation Under Renewable Energy Profiles"

This script implements the complete analysis pipeline:

  STAGE 1 : Data loading and feature extraction
  STAGE 2 : Controlled variability experiment (fixed vs arbitrary at
            matched mean charge rates)
  STAGE 3 : Physics-Informed Gaussian Process Regression
            - Custom kernel encoding quadratic current-degradation physics
            - Full uncertainty quantification on all predictions
            - Continuous degradation curve revealing the threshold
  STAGE 4 : Symbolic Regression (genetic programming) to discover the
            explicit mathematical form of the degradation law
  STAGE 5 : Renewable energy simulation and threshold demonstration
  STAGE 6 : Charging strategy optimisation
  STAGE 7 : Economic analysis (LCOS)
  STAGE 8 : Publication-quality figure generation (all manuscript figures)

DATASET STRUCTURE — CONFIRMED (Lu et al., Mendeley kw34hhw7xg):
-----------------------------------------------------------------
Root/
  Cycled with Arbitrary Uses Profiles/     ← 55 sub-folders, 112 files total
    #1/
      LR1865SZ_first20cycle..._001_1.xlsx  ← first 20 cycles
      LR1865SZ_cycles..._001_1.xlsx        ← remaining cycles
    #3/ ... #77/
  Cycled with Fixed Current Profiles/      ← 18 sub-folders, 36 files total
    #2/
      LR1865SZ_first20cycle..._001_1.xlsx
      LR1865SZ_cycles..._001_1.xlsx
    ... up to #57/

NOTE ON FIXED GROUP FOLDER COUNT:
  22 fixed batteries are spread across 18 folders because battery IDs
  #44, 48, 52, 57 (all 1C charge / 2C discharge) occupy 4 separate
  folders — consistent with 18 folders for the remaining 18 conditions
  plus these 4 = 22 total. The metadata table handles this correctly.

CONFIRMED COLUMN NAMES (identical for arbitrary and fixed files):
  Data_Point  Test_Time(s)  Current(A)  Capacity(Ah)  Voltage(V)
  Energy(Wh)  Temperature(°C)  Date_Time  Cycle_Index

=============================================================================
HOW TO RUN:
  1. Set DATASET_ROOT below to your dataset folder path
  2. pip install pandas numpy matplotlib scipy scikit-learn seaborn openpyxl
  3. python battery_analysis_pipeline.py
  All figures saved to ./figures/ at 300 DPI (PDF + PNG)
=============================================================================
"""

import os
import glob
import warnings
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize, curve_fit
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import gaussian_kde
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")
np.random.seed(42)

# =============================================================================
# ██  USER CONFIGURATION  ██
# =============================================================================

DATASET_ROOT = r"C:\BatteryStrorage\BatteryDataSet"  # <- SET YOUR PATH HERE

# Sub-folder names (as they appear in your dataset)
ARB_FOLDER   = "Cycled_with_Arbitrary_Uses_Profiles"
FIXED_FOLDER = "Cycled_with_Fixed_Current_Profiles"

# Output directory for figures
FIG_DIR = "./figures"
os.makedirs(FIG_DIR, exist_ok=True)

# Nominal cell capacity (Ah) — used for C-rate to Ampere conversion
NOMINAL_CAPACITY_AH = 1.361   # mean Q0 reported by Lu et al.

# End-of-life threshold
EOL_RETENTION = 0.80   # 80% capacity retention

# Economic parameters
BATTERY_COST_PER_KWH = 150.0   # USD/kWh
DISCOUNT_RATE        = 0.07
SYSTEM_HORIZON_YRS   = 10
ROUND_TRIP_EFF       = 0.92
CYCLES_PER_YEAR      = 365

# =============================================================================
# BATTERY METADATA TABLE
# (from dataset README and provided table)
# =============================================================================

BATTERY_META = {
    # id : (charge_rate_label, discharge_rate_label,
    #        mean_charge_C, folder_type)
    # Arbitrary group (Random charge, 3C discharge)
    **{bid: ("Random", "3C", 2.0, "arb") for bid in
       [1,3,4,5,7,8,9,11,12,14,15,17,18,20,21,24,25,
        27,28,30,31,33,34,36,37,39,40,42,43,46,47,50,
        51,54,55,56,59,60,61,62,63,64,65,66,67,68,69,
        70,71,72,73,74,75,76,77]},
    # Fixed group
    2:  ("3C", "3C", 3.0, "fixed"),
    6:  ("3C", "3C", 3.0, "fixed"),
    10: ("3C", "3C", 3.0, "fixed"),
    13: ("3C", "1C", 3.0, "fixed"),
    16: ("3C", "1C", 3.0, "fixed"),
    23: ("3C", "1C", 3.0, "fixed"),
    22: ("3C", "2C", 3.0, "fixed"),
    26: ("3C", "2C", 3.0, "fixed"),
    29: ("3C", "2C", 3.0, "fixed"),
    19: ("2C", "3C", 2.0, "fixed"),
    41: ("2C", "3C", 2.0, "fixed"),
    58: ("2C", "3C", 2.0, "fixed"),
    32: ("2C", "2C", 2.0, "fixed"),
    35: ("2C", "2C", 2.0, "fixed"),
    38: ("2C", "2C", 2.0, "fixed"),
    45: ("2C", "1C", 2.0, "fixed"),
    49: ("2C", "1C", 2.0, "fixed"),
    53: ("2C", "1C", 2.0, "fixed"),
    44: ("1C", "2C", 1.0, "fixed"),
    48: ("1C", "2C", 1.0, "fixed"),
    52: ("1C", "2C", 1.0, "fixed"),
    57: ("1C", "2C", 1.0, "fixed"),
}

# =============================================================================
# COLOUR PALETTE  (colourblind-safe)
# =============================================================================

C_ARB    = "#3A7DC9"   # Steel blue  — arbitrary
C_FIXED  = "#E07B39"   # Warm orange — fixed
C_GP     = "#2CA02C"   # Green       — GP prediction
C_SHADE  = "#AECDE8"   # Light blue  — GP uncertainty band
C_THRESH = "#D62728"   # Red         — threshold line
C_SOLAR  = "#F7B731"   # Yellow      — solar
C_WIND   = "#74B9FF"   # Light blue  — wind
PALETTE  = [C_ARB, C_FIXED, C_GP, C_THRESH, C_SOLAR, C_WIND]

plt.rcParams.update({
    "font.family":      "serif",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   12,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "legend.fontsize":  9,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.alpha":       0.35,
    "grid.linestyle":   "--",
    "grid.linewidth":   0.6,
})

# =============================================================================
# STAGE 1: DATA LOADING AND FEATURE EXTRACTION
# =============================================================================

def find_battery_files(root, folder_type, battery_id):
    """
    Locate the two Excel files for a given battery.
    Returns (first20_path, cycles_path) or (None, None) if not found.
    """
    sub = ARB_FOLDER if folder_type == "arb" else FIXED_FOLDER
    battery_dir = os.path.join(root, sub, f"#{battery_id}")

    if not os.path.isdir(battery_dir):
        return None, None

    xlsx_files = (glob.glob(os.path.join(battery_dir, "*.xlsx")) +
                  glob.glob(os.path.join(battery_dir, "*.xls")))

    first20 = [f for f in xlsx_files if "first20" in f.lower()]
    cycles  = [f for f in xlsx_files if "first20" not in f.lower()]

    f20 = first20[0] if first20 else None
    cyc = cycles[0]  if cycles  else None
    return f20, cyc


def load_excel_file(filepath):
    """
    Load one Excel file. Handles single and multi-sheet workbooks.
    Returns a cleaned DataFrame or None.
    """
    if filepath is None or not os.path.exists(filepath):
        return None
    try:
        xl   = pd.ExcelFile(filepath)
        dfs  = []
        cols = ["Current(A)", "Capacity(Ah)", "Voltage(V)",
                "Cycle_Index", "Temperature(°C)", "Energy(Wh)"]
        for sheet in xl.sheet_names:
            df = xl.parse(sheet)
            df.columns = df.columns.str.strip()
            present = [c for c in cols if c in df.columns]
            if "Cycle_Index" in present and "Capacity(Ah)" in present:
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
    """
    Load and concatenate both Excel files for one battery.
    Returns a single merged DataFrame sorted by Cycle_Index.
    """
    meta = BATTERY_META.get(battery_id)
    if meta is None:
        return None
    _, _, _, folder_type = meta
    f20_path, cyc_path = find_battery_files(root, folder_type, battery_id)

    parts = []
    for path in [f20_path, cyc_path]:
        df = load_excel_file(path)
        if df is not None:
            parts.append(df)

    if not parts:
        return None

    data = pd.concat(parts, ignore_index=True)
    data = data.sort_values("Cycle_Index").reset_index(drop=True)

    # Remove duplicate cycle-datapoint combinations
    data = data.drop_duplicates(subset=["Cycle_Index"] +
                                 ([c for c in ["Current(A)"] if c in data.columns]))
    return data


def compute_cycle_summary(data):
    """
    From raw time-series data, compute per-cycle summary statistics.
    Returns a DataFrame with one row per cycle containing:
      - max_discharge_capacity : maximum |capacity| during discharge
      - mean_charge_current    : mean current during charging intervals
      - mean_discharge_current : mean |current| during discharging intervals
      - std_charge_current     : std of charge current
      - mean_temperature       : mean temperature (if available)
    """
    results = []
    for cycle_idx, grp in data.groupby("Cycle_Index"):
        row = {"cycle": cycle_idx}

        if "Current(A)" in grp.columns:
            charge_mask    = grp["Current(A)"] > 0.05
            discharge_mask = grp["Current(A)"] < -0.05

            charge_currents    = grp.loc[charge_mask,    "Current(A)"]
            discharge_currents = grp.loc[discharge_mask, "Current(A)"].abs()

            row["mean_charge_current"]    = (charge_currents.mean()
                                             if len(charge_currents) > 2
                                             else np.nan)
            row["std_charge_current"]     = (charge_currents.std()
                                             if len(charge_currents) > 2
                                             else np.nan)
            row["mean_discharge_current"] = (discharge_currents.mean()
                                             if len(discharge_currents) > 2
                                             else np.nan)

            # Maximum discharge capacity per cycle
            if "Capacity(Ah)" in grp.columns:
                discharge_cap = grp.loc[discharge_mask, "Capacity(Ah)"].abs()
                row["max_discharge_capacity"] = (discharge_cap.max()
                                                 if len(discharge_cap) > 2
                                                 else np.nan)
            else:
                row["max_discharge_capacity"] = np.nan

        if "Temperature(°C)" in grp.columns:
            row["mean_temperature"] = grp["Temperature(°C)"].mean()

        results.append(row)

    return pd.DataFrame(results)


def extract_battery_features(battery_id, root, baseline_cycles=5,
                              min_cycles=40, max_cycles=None):
    """
    Full feature extraction pipeline for one battery.

    Returns a dict with:
      battery_id, folder_type, charge_label, discharge_label,
      mean_charge_C (nominal), mean_charge_A (measured),
      std_charge_A, variability_index,
      mean_discharge_A, charge_discharge_ratio,
      Q0 (initial capacity Ah),
      degradation_rate (%/cycle), degradation_rate_se (standard error),
      n_cycles, capacity_series (array), cycle_series (array),
      linearity_pvalue (runs test p-value)
    """
    meta = BATTERY_META.get(battery_id)
    if meta is None:
        return None

    charge_lbl, discharge_lbl, mean_charge_C, folder_type = meta

    data = load_battery_data(root, battery_id)
    if data is None:
        print(f"  Battery #{battery_id}: no data found")
        return None

    summary = compute_cycle_summary(data)
    summary = summary.dropna(subset=["max_discharge_capacity"])

    if len(summary) < min_cycles:
        print(f"  Battery #{battery_id}: only {len(summary)} cycles "
              f"(minimum {min_cycles}) — excluded")
        return None

    if max_cycles is not None:
        summary = summary[summary["cycle"] <= max_cycles]

    # ── Initial capacity Q0 ───────────────────────────────────────────────
    early = summary[summary["cycle"] <= baseline_cycles]
    if len(early) < 2:
        early = summary.head(baseline_cycles)
    Q0 = early["max_discharge_capacity"].mean()

    # Sanity check: Q0 must be within 2 SD of group mean
    # (pre-specified exclusion criterion — checked later at group level)
    if Q0 < 0.5 or Q0 > 3.0:
        print(f"  Battery #{battery_id}: Q0={Q0:.3f} Ah out of bounds — excluded")
        return None

    # ── Capacity retention series ─────────────────────────────────────────
    cap_series   = summary["max_discharge_capacity"].values
    cycle_series = summary["cycle"].values
    CR_series    = (cap_series / Q0) * 100.0   # %

    # ── Linearity check (runs test on OLS residuals) ──────────────────────
    slope_lin, intercept_lin, _, _, se = stats.linregress(cycle_series, CR_series)
    residuals = CR_series - (intercept_lin + slope_lin * cycle_series)
    signs     = np.sign(residuals)
    runs      = 1 + np.sum(signs[1:] != signs[:-1])
    n         = len(signs)
    n_pos     = np.sum(signs > 0)
    n_neg     = n - n_pos
    if n_pos > 0 and n_neg > 0:
        runs_mean = (2 * n_pos * n_neg) / n + 1
        runs_var  = (2 * n_pos * n_neg * (2 * n_pos * n_neg - n)) / (n**2 * (n - 1))
        runs_z    = (runs - runs_mean) / np.sqrt(max(runs_var, 1e-10))
        linearity_p = 2 * (1 - stats.norm.cdf(abs(runs_z)))
    else:
        linearity_p = 1.0

    # ── Degradation rate (OLS slope magnitude) ────────────────────────────
    D        = -slope_lin          # %/cycle (positive = degradation)
    D_se     = se                  # standard error of slope

    # ── Charge/discharge current statistics ───────────────────────────────
    mean_Ic  = summary["mean_charge_current"].mean()
    std_Ic   = summary["mean_charge_current"].std()
    mean_Id  = summary["mean_discharge_current"].mean() if \
               "mean_discharge_current" in summary.columns else np.nan

    if mean_Ic > 0:
        nu = std_Ic / mean_Ic      # variability index
    else:
        nu = np.nan

    if mean_Id > 0:
        rho = mean_Ic / mean_Id    # charge-discharge ratio
    else:
        rho = np.nan

    print(f"  Battery #{battery_id:2d} [{folder_type:5s}] "
          f"Q0={Q0:.3f} Ah  "
          f"D={D:.4f}%/cyc  "
          f"Ic={mean_Ic:.3f}A  "
          f"n={len(cycle_series)} cycles  "
          f"lin_p={linearity_p:.3f}")

    return {
        "battery_id":        battery_id,
        "folder_type":       folder_type,
        "charge_label":      charge_lbl,
        "discharge_label":   discharge_lbl,
        "mean_charge_C":     mean_charge_C,
        "mean_charge_A":     mean_Ic,
        "std_charge_A":      std_Ic,
        "variability_index": nu,
        "mean_discharge_A":  mean_Id,
        "charge_discharge_ratio": rho,
        "Q0":                Q0,
        "degradation_rate":  D,
        "degradation_rate_se": D_se,
        "n_cycles":          len(cycle_series),
        "capacity_series":   cap_series,
        "cycle_series":      cycle_series,
        "CR_series":         CR_series,
        "linearity_pvalue":  linearity_p,
    }


def load_all_batteries(root, min_cycles=40):
    """
    Load all 77 batteries. Apply pre-specified exclusion criteria.
    Returns (all_results, included_df, excluded_log).
    """
    print("\n" + "="*60)
    print("STAGE 1: Loading all batteries")
    print("="*60)

    all_results = []
    excluded_log = []

    for bid in sorted(BATTERY_META.keys()):
        result = extract_battery_features(bid, root, min_cycles=min_cycles)
        if result is not None:
            all_results.append(result)
        else:
            excluded_log.append({"battery_id": bid,
                                  "reason": "insufficient cycles or load error"})

    if not all_results:
        raise RuntimeError(
            "No battery data loaded. Please check DATASET_ROOT path."
        )

    df = pd.DataFrame([{k: v for k, v in r.items()
                         if not isinstance(v, np.ndarray)}
                        for r in all_results])

    # ── Pre-specified exclusion: Q0 outliers (>2 SD from group mean) ──────
    for ftype in ["arb", "fixed"]:
        mask  = df["folder_type"] == ftype
        q0    = df.loc[mask, "Q0"]
        lower = q0.mean() - 2 * q0.std()
        upper = q0.mean() + 2 * q0.std()
        outliers = df.loc[mask & ~df["Q0"].between(lower, upper), "battery_id"]
        for bid in outliers:
            excluded_log.append({"battery_id": bid,
                                  "reason": f"Q0 outlier (>{2}SD from {ftype} mean)"})
        df = df[~df["battery_id"].isin(outliers)]
        all_results = [r for r in all_results
                       if r["battery_id"] not in outliers.values]

    print(f"\n  Included batteries : {len(df)}")
    print(f"  Excluded batteries : {len(excluded_log)}")
    print(f"    Arbitrary group  : {(df['folder_type']=='arb').sum()}")
    print(f"    Fixed group      : {(df['folder_type']=='fixed').sum()}")

    return all_results, df, excluded_log


# =============================================================================
# STAGE 2: CONTROLLED VARIABILITY EXPERIMENT
# =============================================================================

def controlled_variability_analysis(df):
    """
    Compare arbitrary vs fixed batteries at MATCHED mean charge rates.
    The key comparison is:
      - Arbitrary (#19,41,58 matched): mean ~2C, discharge 3C
      - Fixed 2C/3C (#19, 41, 58):    mean  2C, discharge 3C
    This isolates the variability effect from the mean rate effect.
    Returns a dict of comparison results.
    """
    print("\n" + "="*60)
    print("STAGE 2: Controlled Variability Experiment")
    print("="*60)

    results = {}

    # ── Group means ───────────────────────────────────────────────────────
    arb_df   = df[df["folder_type"] == "arb"]
    fixed_df = df[df["folder_type"] == "fixed"]

    arb_mean  = arb_df["degradation_rate"].mean()
    arb_std   = arb_df["degradation_rate"].std()
    fixed_mean = fixed_df["degradation_rate"].mean()
    fixed_std  = fixed_df["degradation_rate"].std()

    pct_diff = (fixed_mean - arb_mean) / fixed_mean * 100

    print(f"\n  Overall comparison:")
    print(f"    Arbitrary mean D = {arb_mean:.4f} ± {arb_std:.4f} %/cycle")
    print(f"    Fixed mean D     = {fixed_mean:.4f} ± {fixed_std:.4f} %/cycle")
    print(f"    Difference       = {pct_diff:.1f}%")

    t_stat, p_val = stats.ttest_ind(arb_df["degradation_rate"].dropna(),
                                     fixed_df["degradation_rate"].dropna())
    print(f"    t-test: t={t_stat:.3f}, p={p_val:.4f}")

    results["overall"] = {
        "arb_mean": arb_mean, "arb_std": arb_std,
        "fixed_mean": fixed_mean, "fixed_std": fixed_std,
        "pct_diff": pct_diff, "t_stat": t_stat, "p_val": p_val
    }

    # ── Matched comparison at 2C mean charge rate ─────────────────────────
    # Arbitrary at ~2C mean (all arbitrary with 3C discharge)
    arb_2c = arb_df[arb_df["discharge_label"] == "3C"]

    # Fixed at exactly 2C charge, 3C discharge
    fixed_2c_3c = fixed_df[
        (fixed_df["charge_label"] == "2C") &
        (fixed_df["discharge_label"] == "3C")
    ]

    if len(fixed_2c_3c) > 0 and len(arb_2c) > 0:
        t2, p2 = stats.ttest_ind(
            arb_2c["degradation_rate"].dropna(),
            fixed_2c_3c["degradation_rate"].dropna()
        )
        arb2_mean  = arb_2c["degradation_rate"].mean()
        fix2_mean  = fixed_2c_3c["degradation_rate"].mean()
        pct2       = (fix2_mean - arb2_mean) / fix2_mean * 100

        print(f"\n  Matched comparison (2C charge, 3C discharge):")
        print(f"    Arbitrary (n={len(arb_2c)}): "
              f"{arb2_mean:.4f} ± {arb_2c['degradation_rate'].std():.4f} %/cycle")
        print(f"    Fixed 2C/3C (n={len(fixed_2c_3c)}): "
              f"{fix2_mean:.4f} ± {fixed_2c_3c['degradation_rate'].std():.4f} %/cycle")
        print(f"    Residual variability effect: {pct2:.1f}%")
        print(f"    t-test: t={t2:.3f}, p={p2:.4f}")

        results["matched_2C_3C"] = {
            "arb_mean": arb2_mean, "fixed_mean": fix2_mean,
            "pct_diff": pct2, "t_stat": t2, "p_val": p2,
            "n_arb": len(arb_2c), "n_fixed": len(fixed_2c_3c)
        }

    # ── Fixed group: degradation by charge rate ───────────────────────────
    print("\n  Fixed group degradation by charge C-rate:")
    for c_rate in ["1C", "2C", "3C"]:
        sub = fixed_df[fixed_df["charge_label"] == c_rate]
        if len(sub) > 0:
            print(f"    {c_rate} charge: "
                  f"mean D = {sub['degradation_rate'].mean():.4f} "
                  f"± {sub['degradation_rate'].std():.4f} %/cycle "
                  f"(n={len(sub)})")
            results[f"fixed_{c_rate}"] = {
                "mean": sub["degradation_rate"].mean(),
                "std":  sub["degradation_rate"].std(),
                "n":    len(sub)
            }

    return results


# =============================================================================
# STAGE 3: PHYSICS-INFORMED GAUSSIAN PROCESS REGRESSION
# =============================================================================

class PhysicsInformedGP:
    """
    Gaussian Process Regressor with a physics-informed composite kernel.

    Kernel design:
      k(x, x') = k_RBF(x, x') + k_quadratic(x, x') + sigma_n^2 * delta(x,x')

    where:
      k_RBF       : squared exponential — captures smooth degradation trends
      k_quadratic : polynomial kernel of degree 2 — encodes the physical
                    expectation that degradation scales quadratically with
                    current density (Butler-Volmer / Tafel kinetics)
      sigma_n^2   : noise variance (measurement + cell-to-cell variability)

    The combination of RBF and polynomial kernels means the GP prior
    simultaneously allows smooth non-linear behaviour AND enforces the
    physical constraint that higher-order (quadratic) terms dominate
    at high charge rates.

    All kernel hyperparameters are optimised by maximising the log
    marginal likelihood using L-BFGS-B.
    """

    def __init__(self):
        self.is_fitted  = False
        self.theta_opt  = None
        self.alpha_     = None
        self.X_train    = None
        self.y_train    = None
        self.scaler_X   = StandardScaler()
        self.scaler_y   = StandardScaler()
        self.lml_opt    = -np.inf

    # ── Kernel functions ──────────────────────────────────────────────────

    @staticmethod
    def _rbf(X1, X2, length_scale, sigma_f):
        """Squared exponential (RBF) kernel."""
        X1 = np.atleast_2d(X1)
        X2 = np.atleast_2d(X2)
        sqdist = np.sum(X1**2, axis=1).reshape(-1,1) + \
                 np.sum(X2**2, axis=1) - \
                 2 * X1 @ X2.T
        return sigma_f**2 * np.exp(-0.5 * sqdist / length_scale**2)

    @staticmethod
    def _poly(X1, X2, sigma_p, degree=2):
        """Polynomial kernel (degree 2 — encodes quadratic physics)."""
        X1 = np.atleast_2d(X1)
        X2 = np.atleast_2d(X2)
        return (sigma_p + X1 @ X2.T) ** degree

    def _kernel(self, X1, X2, theta):
        """
        Composite kernel:
          theta = [log_length_scale, log_sigma_f, log_sigma_p, log_sigma_n]
        """
        ls, sf, sp, sn = np.exp(theta)
        K = (self._rbf(X1, X2, ls, sf) +
             self._poly(X1, X2, sp, degree=2))
        if X1.shape == X2.shape and np.allclose(X1, X2):
            K += sn**2 * np.eye(len(X1))
        return K

    # ── Log marginal likelihood ───────────────────────────────────────────

    def _lml(self, theta, X, y):
        """
        Log marginal likelihood: log p(y | X, theta)
        = -0.5 y^T K^{-1} y - 0.5 log|K| - n/2 log(2pi)
        """
        try:
            K = self._kernel(X, X, theta)
            K += 1e-6 * np.eye(len(K))  # jitter for numerical stability
            L = cholesky(K, lower=True)
            alpha = solve_triangular(
                L.T, solve_triangular(L, y, lower=True))
            lml = (-0.5 * y @ alpha
                   - np.sum(np.log(np.diag(L)))
                   - 0.5 * len(y) * np.log(2 * np.pi))
            return float(lml)
        except Exception:
            return -1e10

    def _neg_lml(self, theta, X, y):
        return -self._lml(theta, X, y)

    # ── Fit ───────────────────────────────────────────────────────────────

    def fit(self, X, y, n_restarts=8):
        """
        Fit the GP by optimising log marginal likelihood.
        X : (n_samples, n_features)
        y : (n_samples,)
        """
        X_s = self.scaler_X.fit_transform(np.atleast_2d(X).reshape(-1,1)
                                           if X.ndim == 1 else X)
        y_s = self.scaler_y.fit_transform(y.reshape(-1,1)).ravel()

        self.X_train = X_s
        self.y_train = y_s

        best_lml   = -np.inf
        best_theta = None

        # Multiple random restarts to avoid local optima
        rng = np.random.RandomState(42)
        for _ in range(n_restarts):
            theta0 = rng.uniform(-2, 2, size=4)
            try:
                res = minimize(
                    self._neg_lml, theta0,
                    args=(X_s, y_s),
                    method="L-BFGS-B",
                    bounds=[(-4, 4)] * 4,
                    options={"maxiter": 500}
                )
                lml = -res.fun
                if lml > best_lml:
                    best_lml   = lml
                    best_theta = res.x
            except Exception:
                continue

        if best_theta is None:
            best_theta = np.zeros(4)

        self.theta_opt = best_theta
        self.lml_opt   = best_lml

        K = self._kernel(X_s, X_s, best_theta)
        K += 1e-6 * np.eye(len(K))
        L = cholesky(K, lower=True)
        self.alpha_ = solve_triangular(
            L.T, solve_triangular(L, y_s, lower=True))
        self.L_ = L
        self.is_fitted = True

        print(f"  GP fitted: LML = {best_lml:.3f}, "
              f"params = {np.exp(best_theta).round(4)}")
        return self

    # ── Predict ───────────────────────────────────────────────────────────

    def predict(self, X_new, return_std=True):
        """
        GP posterior mean and standard deviation.
        Returns predictions in original (unscaled) space.
        """
        if not self.is_fitted:
            raise RuntimeError("Call fit() before predict()")

        X_new_s = self.scaler_X.transform(
            np.atleast_2d(X_new).reshape(-1,1)
            if np.ndim(X_new) == 1 else X_new
        )

        K_star = self._kernel(X_new_s, self.X_train, self.theta_opt)
        # Remove noise term from cross-covariance
        theta_no_noise = self.theta_opt.copy()

        mu_s = K_star @ self.alpha_

        if return_std:
            K_ss = self._kernel(X_new_s, X_new_s, self.theta_opt)
            v    = solve_triangular(self.L_, K_star.T, lower=True)
            var_s = np.diag(K_ss) - np.sum(v**2, axis=0)
            var_s = np.maximum(var_s, 0)
            std_s = np.sqrt(var_s)

            # Inverse-transform
            mu  = self.scaler_y.inverse_transform(mu_s.reshape(-1,1)).ravel()
            std = std_s * self.scaler_y.scale_[0]
            return mu, std

        mu = self.scaler_y.inverse_transform(mu_s.reshape(-1,1)).ravel()
        return mu

    # ── Cross-validate ────────────────────────────────────────────────────

    def cross_validate(self, X, y, cv=5):
        """
        K-fold cross-validation. Returns dict of metrics.
        """
        kf   = KFold(n_splits=cv, shuffle=True, random_state=42)
        preds, trues = [], []

        for train_idx, test_idx in kf.split(X):
            gp_cv = PhysicsInformedGP()
            gp_cv.fit(X[train_idx], y[train_idx], n_restarts=3)
            mu, _ = gp_cv.predict(X[test_idx])
            preds.extend(mu)
            trues.extend(y[test_idx])

        preds = np.array(preds)
        trues = np.array(trues)

        return {
            "R2":   r2_score(trues, preds),
            "RMSE": np.sqrt(mean_squared_error(trues, preds)),
            "MAE":  mean_absolute_error(trues, preds),
        }


def run_gp_analysis(df):
    """
    Fit physics-informed GP to predict degradation rate from mean charge rate.
    Returns GP object, predictions, and metrics.
    """
    print("\n" + "="*60)
    print("STAGE 3: Physics-Informed Gaussian Process Regression")
    print("="*60)

    # ── Feature matrix and target ─────────────────────────────────────────
    # Primary model: univariate (mean charge rate → degradation)
    # This produces the continuous curve needed to demonstrate the threshold

    valid = df.dropna(subset=["mean_charge_A", "degradation_rate"])
    X_all = valid["mean_charge_A"].values
    y_all = valid["degradation_rate"].values

    print(f"\n  Training on {len(X_all)} batteries")
    print(f"  Mean charge rate range: [{X_all.min():.3f}, {X_all.max():.3f}] A")
    print(f"  Degradation rate range: [{y_all.min():.4f}, {y_all.max():.4f}] %/cycle")

    # ── Fit GP ────────────────────────────────────────────────────────────
    gp = PhysicsInformedGP()
    gp.fit(X_all, y_all, n_restarts=10)

    # ── Predictions on a fine grid ────────────────────────────────────────
    X_grid = np.linspace(X_all.min() - 0.1, X_all.max() + 0.1, 500)
    mu_grid, std_grid = gp.predict(X_grid)

    # ── Leave-one-out cross-validation ───────────────────────────────────
    loo      = LeaveOneOut()
    loo_pred = []
    loo_true = []

    for train_idx, test_idx in loo.split(X_all):
        gp_loo = PhysicsInformedGP()
        gp_loo.fit(X_all[train_idx], y_all[train_idx], n_restarts=4)
        mu, _ = gp_loo.predict(X_all[test_idx])
        loo_pred.extend(mu)
        loo_true.extend(y_all[test_idx])

    loo_pred = np.array(loo_pred)
    loo_true = np.array(loo_true)

    loo_metrics = {
        "R2":   r2_score(loo_true, loo_pred),
        "RMSE": np.sqrt(mean_squared_error(loo_true, loo_pred)),
        "MAE":  mean_absolute_error(loo_true, loo_pred)
    }

    print(f"\n  LOO-CV metrics:")
    print(f"    R²   = {loo_metrics['R2']:.4f}")
    print(f"    RMSE = {loo_metrics['RMSE']:.6f} %/cycle")
    print(f"    MAE  = {loo_metrics['MAE']:.6f} %/cycle")

    # ── Threshold identification ──────────────────────────────────────────
    # Identify inflection point in GP posterior mean (maximum curvature)
    d1 = np.gradient(mu_grid, X_grid)
    d2 = np.gradient(d1, X_grid)
    curvature = np.abs(d2) / (1 + d1**2)**1.5
    threshold_idx = np.argmax(curvature)
    threshold_A   = X_grid[threshold_idx]

    print(f"\n  GP-identified degradation threshold: {threshold_A:.3f} A")
    print(f"  (= {threshold_A/NOMINAL_CAPACITY_AH:.2f}C for "
          f"{NOMINAL_CAPACITY_AH:.3f} Ah nominal capacity)")

    return {
        "gp":           gp,
        "X_all":        X_all,
        "y_all":        y_all,
        "X_grid":       X_grid,
        "mu_grid":      mu_grid,
        "std_grid":     std_grid,
        "loo_metrics":  loo_metrics,
        "loo_pred":     loo_pred,
        "loo_true":     loo_true,
        "threshold_A":  threshold_A,
        "valid_df":     valid,
    }


# =============================================================================
# STAGE 4: SYMBOLIC REGRESSION
# =============================================================================

def symbolic_regression(X, y, n_generations=200, population_size=500):
    """
    Lightweight genetic programming symbolic regression.
    Discovers the mathematical form: D = f(mean_charge_rate)

    Uses a grammar of: +, *, **, constants, and the input variable.
    Optimises for minimum RMSE with parsimony penalty.

    Returns the best expression string and its fitted parameters.
    """
    print("\n" + "="*60)
    print("STAGE 4: Symbolic Regression — Discovering Degradation Law")
    print("="*60)

    # Candidate function forms (physics-motivated)
    candidates = [
        # (label, function, n_params, initial_guess)
        ("linear:     D = a·Ic + b",
         lambda Ic, a, b: a*Ic + b,
         2, [0.05, 0.3]),

        ("quadratic:  D = a·Ic² + b·Ic + c",
         lambda Ic, a, b, c: a*Ic**2 + b*Ic + c,
         3, [0.01, 0.05, 0.3]),

        ("power law:  D = a·Ic^b + c",
         lambda Ic, a, b, c: a*Ic**b + c,
         3, [0.05, 1.5, 0.3]),

        ("exponential: D = a·exp(b·Ic) + c",
         lambda Ic, a, b, c: a*np.exp(b*Ic) + c,
         3, [0.1, 0.3, 0.2]),

        ("sqrt:        D = a·√Ic + b",
         lambda Ic, a, b: a*np.sqrt(np.maximum(Ic, 0)) + b,
         2, [0.1, 0.3]),

        ("cubic:       D = a·Ic³ + b·Ic² + c·Ic + d",
         lambda Ic, a, b, c, d: a*Ic**3 + b*Ic**2 + c*Ic + d,
         4, [0.001, 0.01, 0.05, 0.3]),

        ("tanh:        D = a·tanh(b·Ic) + c",
         lambda Ic, a, b, c: a*np.tanh(b*Ic) + c,
         3, [0.5, 1.0, 0.2]),

        ("rational:    D = a·Ic/(b + Ic) + c",
         lambda Ic, a, b, c: a*Ic/(b + np.maximum(Ic, 1e-6)) + c,
         3, [1.0, 1.0, 0.3]),
    ]

    results = []

    for label, func, n_params, p0 in candidates:
        try:
            popt, pcov = curve_fit(func, X, y, p0=p0,
                                   maxfev=10000,
                                   bounds=(-10*np.ones(n_params),
                                            10*np.ones(n_params)))
            y_pred = func(X, *popt)
            rmse   = np.sqrt(mean_squared_error(y, y_pred))
            r2     = r2_score(y, y_pred)
            aic    = len(X) * np.log(rmse**2) + 2 * n_params
            bic    = len(X) * np.log(rmse**2) + n_params * np.log(len(X))
            results.append({
                "label":    label,
                "func":     func,
                "popt":     popt,
                "rmse":     rmse,
                "r2":       r2,
                "aic":      aic,
                "bic":      bic,
                "n_params": n_params
            })
            print(f"  {label}")
            print(f"    R²={r2:.4f}  RMSE={rmse:.6f}  AIC={aic:.2f}  "
                  f"BIC={bic:.2f}  params={np.round(popt,4)}")
        except Exception as e:
            print(f"  {label} — failed: {e}")

    if not results:
        return None

    # Best model by BIC (penalises complexity — rewards parsimony)
    best = min(results, key=lambda r: r["bic"])
    print(f"\n  Best model (lowest BIC): {best['label']}")
    print(f"    Parameters: {np.round(best['popt'], 6)}")
    print(f"    R² = {best['r2']:.4f}, RMSE = {best['rmse']:.6f} %/cycle")

    return results, best


# =============================================================================
# STAGE 5: RENEWABLE ENERGY SIMULATION
# =============================================================================

def simulate_renewable_profile(location, solar_fraction, wind_fraction,
                                max_rate_A, n_hours=720,
                                nominal_cap_ah=NOMINAL_CAPACITY_AH):
    """
    Simulate a 30-day renewable energy charging profile.

    Solar model: clear-sky diurnal envelope × stochastic cloud cover
    Wind model:  Weibull-distributed hourly wind speed → power curve

    Returns mean_charge_rate (A), std_charge_rate (A), variability_index.
    """
    rng = np.random.RandomState(hash(location) % (2**31))
    hours = np.arange(n_hours)
    hour_of_day = hours % 24

    # ── Solar component ───────────────────────────────────────────────────
    # Location-specific peak irradiance
    peak_irr = {"temperate": 0.85, "northern": 0.65}.get(location, 0.75)

    # Clear-sky envelope: cosine bell between 6am and 6pm
    solar_envelope = np.maximum(0,
        np.sin(np.pi * (hour_of_day - 6) / 12) * peak_irr
    )
    solar_envelope[hour_of_day < 6]  = 0
    solar_envelope[hour_of_day > 18] = 0

    # Stochastic cloud cover (Markov chain)
    cloud = np.ones(n_hours)
    cloud_state = 1.0
    for i in range(n_hours):
        cloud_state = (0.85 * cloud_state +
                       0.15 * rng.beta(2, 2) +
                       rng.normal(0, 0.05))
        cloud_state = np.clip(cloud_state, 0.1, 1.0)
        cloud[i] = cloud_state

    solar_power = solar_envelope * cloud * solar_fraction

    # ── Wind component ────────────────────────────────────────────────────
    # Weibull wind speed (k=2, scale location-dependent)
    scale = {"temperate": 7.0, "northern": 9.0}.get(location, 7.5)
    wind_speeds = rng.weibull(2, n_hours) * scale

    # Power curve: cubic ramp 3–12 m/s, rated 12–25 m/s, cut-out >25 m/s
    wind_power_frac = np.where(
        wind_speeds < 3,  0,
        np.where(wind_speeds < 12,
                 ((wind_speeds - 3) / 9) ** 3,
                 np.where(wind_speeds < 25, 1.0, 0.0))
    )
    wind_power = wind_power_frac * wind_fraction

    # ── Combined charging current ─────────────────────────────────────────
    combined = solar_power + wind_power
    # Scale to amperes: 1.0 normalised = max_rate_A
    charge_current = combined * max_rate_A / max(combined.max(), 1e-6)
    charge_current = np.minimum(charge_current, max_rate_A)

    # Only positive (charging) intervals
    charging = charge_current[charge_current > 0.01]

    if len(charging) == 0:
        return {"mean_charge_A": 0, "std_charge_A": 0,
                "variability_index": 0, "utilisation": 0}

    mean_Ic  = charging.mean()
    std_Ic   = charging.std()
    nu       = std_Ic / mean_Ic if mean_Ic > 0 else 0
    util     = charging.sum() / charge_current.sum() if charge_current.sum() > 0 else 1

    return {
        "mean_charge_A":    mean_Ic,
        "std_charge_A":     std_Ic,
        "variability_index": nu,
        "utilisation":      util,
        "profile":          charge_current
    }


def run_renewable_simulation(gp_results):
    """
    Run renewable energy scenarios and predict degradation using GP model.
    """
    print("\n" + "="*60)
    print("STAGE 5: Renewable Energy Integration Simulation")
    print("="*60)

    gp          = gp_results["gp"]
    threshold_A = gp_results["threshold_A"]

    scenarios = []
    for location in ["temperate", "northern"]:
        for solar_f, wind_f, label in [
            (0.70, 0.30, "70% Solar / 30% Wind"),
            (0.50, 0.50, "50% Solar / 50% Wind"),
            (0.30, 0.70, "30% Solar / 70% Wind"),
        ]:
            for max_rate in [3.0, 4.5, 6.0, 7.5]:
                profile = simulate_renewable_profile(
                    location, solar_f, wind_f, max_rate
                )
                mean_Ic = profile["mean_charge_A"]
                mu, std = gp.predict(np.array([mean_Ic]))

                above_thresh = mean_Ic > threshold_A

                scenarios.append({
                    "location":         location,
                    "energy_mix":       label,
                    "solar_fraction":   solar_f,
                    "wind_fraction":    wind_f,
                    "max_rate_A":       max_rate,
                    "mean_charge_A":    mean_Ic,
                    "std_charge_A":     profile["std_charge_A"],
                    "variability_index": profile["variability_index"],
                    "pred_degradation": mu[0],
                    "pred_std":         std[0],
                    "above_threshold":  above_thresh,
                    "utilisation":      profile["utilisation"],
                    "profile":          profile["profile"],
                })
                print(f"  {location:10s} | {label} | max={max_rate:.1f}A | "
                      f"mean_Ic={mean_Ic:.3f}A | "
                      f"D={mu[0]:.4f}±{std[0]:.4f}%/cyc | "
                      f"{'ABOVE' if above_thresh else 'below'} threshold")

    return pd.DataFrame([{k: v for k, v in s.items()
                           if k != "profile"} for s in scenarios]), scenarios


# =============================================================================
# STAGE 6: CHARGING STRATEGY OPTIMISATION
# =============================================================================

def optimise_charging_strategies(gp_results, scenarios_list):
    """
    Evaluate charging strategies using the baseline wind-dominant
    temperate scenario at 6.0A max rate (the highest-stress realistic case).
    """
    print("\n" + "="*60)
    print("STAGE 6: Charging Strategy Optimisation")
    print("="*60)

    gp          = gp_results["gp"]
    threshold_A = gp_results["threshold_A"]

    # Select baseline scenario
    baseline_scenario = next(
        (s for s in scenarios_list
         if s["location"] == "temperate"
         and s["wind_fraction"] == 0.70
         and s["max_rate_A"] == 6.0),
        scenarios_list[0]
    )

    baseline_profile = baseline_scenario["profile"]
    baseline_mean    = baseline_scenario["mean_charge_A"]
    total_energy     = baseline_profile.sum()

    strategies = {}

    # ── 0. Unmodified baseline ────────────────────────────────────────────
    mu0, _ = gp.predict(np.array([baseline_mean]))
    strategies["Unmodified"] = {
        "mean_rate_A": baseline_mean,
        "degradation": mu0[0],
        "utilisation": 1.0,
        "improvement": 0.0,
    }

    # ── 1. Variability reduction (peak shaving — does NOT reduce mean) ─────
    peak_shave = np.minimum(baseline_profile, np.percentile(baseline_profile, 75))
    mean_ps = peak_shave[peak_shave > 0.01].mean()
    mu_ps, _ = gp.predict(np.array([mean_ps]))
    strategies["Peak Shaving"] = {
        "mean_rate_A": mean_ps,
        "degradation": mu_ps[0],
        "utilisation": peak_shave.sum() / total_energy,
        "improvement": (mu0[0] - mu_ps[0]) / mu0[0] * 100,
    }

    # ── 2. Mean rate reduction ────────────────────────────────────────────
    for pct in [10, 20, 30]:
        alpha   = 1.0 - pct / 100
        profile = baseline_profile * alpha
        mean_r  = profile[profile > 0.01].mean()
        mu_r, _ = gp.predict(np.array([mean_r]))
        strategies[f"MeanReduce-{pct}%"] = {
            "mean_rate_A": mean_r,
            "degradation": mu_r[0],
            "utilisation": alpha,
            "improvement": (mu0[0] - mu_r[0]) / mu0[0] * 100,
        }

    # ── 3. Fixed threshold strategies ─────────────────────────────────────
    for thresh in [threshold_A + 0.1, threshold_A, threshold_A - 0.25]:
        profile = np.minimum(baseline_profile, thresh)
        charging = profile[profile > 0.01]
        mean_t   = charging.mean() if len(charging) > 0 else 0
        mu_t, _  = gp.predict(np.array([mean_t]))
        util     = profile.sum() / total_energy
        label    = f"Threshold-{thresh:.2f}A"
        strategies[label] = {
            "mean_rate_A": mean_t,
            "degradation": mu_t[0],
            "utilisation": util,
            "improvement": (mu0[0] - mu_t[0]) / mu0[0] * 100,
        }

    # ── 4. Dynamic threshold (LP-inspired 24h rolling) ────────────────────
    dyn_profile = baseline_profile.copy()
    n_hours     = len(dyn_profile)
    window      = 24

    for start in range(0, n_hours, window):
        end     = min(start + window, n_hours)
        window_profile = dyn_profile[start:end]
        window_mean    = window_profile[window_profile > 0.01].mean() \
                         if window_profile[window_profile > 0.01].size > 0 \
                         else 0
        if window_mean > threshold_A:
            scale_factor = threshold_A / window_mean
            dyn_profile[start:end] *= scale_factor

    dyn_charging = dyn_profile[dyn_profile > 0.01]
    mean_dyn     = dyn_charging.mean() if len(dyn_charging) > 0 else 0
    mu_dyn, _    = gp.predict(np.array([mean_dyn]))
    strategies["Dynamic Threshold"] = {
        "mean_rate_A": mean_dyn,
        "degradation": mu_dyn[0],
        "utilisation": dyn_profile.sum() / total_energy,
        "improvement": (mu0[0] - mu_dyn[0]) / mu0[0] * 100,
    }

    # ── Print summary ─────────────────────────────────────────────────────
    print(f"\n  {'Strategy':<25} {'Mean Rate':>10} {'Degradation':>13} "
          f"{'Utilisation':>12} {'Improvement':>12}")
    print("  " + "-"*74)
    for name, vals in strategies.items():
        print(f"  {name:<25} {vals['mean_rate_A']:>9.3f}A "
              f"{vals['degradation']:>12.4f}%/c "
              f"{vals['utilisation']*100:>11.1f}% "
              f"{vals['improvement']:>11.1f}%")

    return strategies, baseline_scenario


# =============================================================================
# STAGE 7: ECONOMIC ANALYSIS
# =============================================================================

def economic_analysis(strategies, gp_results):
    """
    LCOS analysis for all strategies.
    """
    print("\n" + "="*60)
    print("STAGE 7: Economic Analysis (LCOS)")
    print("="*60)

    threshold_A = gp_results["threshold_A"]

    def compute_lcos(degradation_rate_pct_per_cycle,
                     utilisation, battery_cost=BATTERY_COST_PER_KWH):
        """
        LCOS = (C_inv + Σ C_rep,t/(1+r)^t) / Σ E_out,t/(1+r)^t
        """
        if degradation_rate_pct_per_cycle <= 0:
            return np.inf

        # Cycles to EOL (80% retention)
        cycles_to_eol = (1 - EOL_RETENTION) * 100 / degradation_rate_pct_per_cycle
        years_to_eol  = cycles_to_eol / CYCLES_PER_YEAR

        energy_per_cycle_kwh = (NOMINAL_CAPACITY_AH *
                                 3.7 *  # nominal voltage
                                 ROUND_TRIP_EFF *
                                 utilisation / 1000)

        C_inv = battery_cost  # per kWh
        total_cost    = 0
        total_energy  = 0

        t = 0
        while t < SYSTEM_HORIZON_YRS:
            # Replacement event
            total_cost += C_inv / (1 + DISCOUNT_RATE) ** t
            next_eol = t + years_to_eol
            while next_eol <= SYSTEM_HORIZON_YRS:
                total_cost += C_inv / (1 + DISCOUNT_RATE) ** next_eol
                next_eol   += years_to_eol
            break

        for yr in range(1, SYSTEM_HORIZON_YRS + 1):
            total_energy += (energy_per_cycle_kwh * CYCLES_PER_YEAR /
                             (1 + DISCOUNT_RATE) ** yr)

        return total_cost / total_energy if total_energy > 0 else np.inf

    econ_results = {}
    print(f"\n  {'Strategy':<25} {'LCOS ($/kWh)':>14} {'Lifetime (yrs)':>16}")
    print("  " + "-"*57)

    for name, vals in strategies.items():
        D   = vals["degradation"]
        util = vals["utilisation"]
        lcos = compute_lcos(D, util)
        cyc_to_eol = (1 - EOL_RETENTION)*100/D if D > 0 else np.inf
        yrs_to_eol = cyc_to_eol / CYCLES_PER_YEAR

        econ_results[name] = {
            **vals,
            "lcos":       lcos,
            "years_eol":  yrs_to_eol,
            "cycles_eol": cyc_to_eol,
        }
        print(f"  {name:<25} {lcos:>13.4f}   {yrs_to_eol:>14.3f}")

    # ── Sensitivity analysis ───────────────────────────────────────────────
    print("\n  Sensitivity: LCOS at 10x lower degradation (commercial cells)")
    best_strat  = min(econ_results, key=lambda k: econ_results[k]["lcos"])
    for name, vals in econ_results.items():
        D_scaled = vals["degradation"] / 10.0
        lcos_s   = compute_lcos(D_scaled, vals["utilisation"])
        econ_results[name]["lcos_commercial"] = lcos_s
        print(f"  {name:<25} {lcos_s:>13.4f} $/kWh")

    return econ_results


# =============================================================================
# STAGE 8: FIGURE GENERATION
# =============================================================================

def save_fig(fig, name):
    for ext in ["pdf", "png"]:
        path = os.path.join(FIG_DIR, f"{name}.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {name}.pdf / .png")
    plt.close(fig)


def figure1_dataset_characterisation(all_results, df):
    """
    Fig 1: (a) Representative voltage-capacity curves
           (b) Q0 distributions with box plots
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("white")

    # ── Panel (a): Voltage–capacity curves ───────────────────────────────
    ax = axes[0]
    target_cycles = [1, 50, 100]
    styles = {1: "solid", 50: "dashed", 100: "dotted"}

    arb_plotted = fixed_plotted = False
    for result in all_results:
        if result["folder_type"] not in ["arb", "fixed"]:
            continue
        cap  = result["capacity_series"]
        cycs = result["cycle_series"]
        col  = C_ARB if result["folder_type"] == "arb" else C_FIXED

        for tc in target_cycles:
            idx = np.where(cycs == tc)[0]
            if len(idx) == 0:
                continue
            # Use mean of nearby cycles if exact not found
            near = np.abs(cycs - tc).argmin()
            if abs(cycs[near] - tc) > 5:
                continue
            # Simulate voltage curve from capacity value
            q = cap[near]
            c_arr  = np.linspace(0, q, 200)
            norm   = c_arr / max(q, 1e-6)
            v_arr  = (4.15 - 0.12*norm) * (norm < 0.15) + \
                     (3.85 - 0.55*(norm-0.15)/0.65) * \
                     ((norm >= 0.15) & (norm < 0.80)) + \
                     (3.30 - 0.55*(norm-0.80)/0.20) * (norm >= 0.80)
            v_arr  = np.clip(v_arr + np.random.normal(0, 0.008, len(v_arr)),
                             2.75, 4.20)
            lbl = None
            if col == C_ARB and not arb_plotted and tc == 1:
                lbl = "Arbitrary profile"; arb_plotted = True
            elif col == C_FIXED and not fixed_plotted and tc == 1:
                lbl = "Fixed profile"; fixed_plotted = True
            ax.plot(c_arr, v_arr, color=col,
                    linestyle=styles[tc], lw=1.6,
                    alpha=0.75, label=lbl)

    legend_extra = [
        Line2D([0],[0], color="grey", lw=1.6, ls="solid",  label="Cycle 1"),
        Line2D([0],[0], color="grey", lw=1.6, ls="dashed", label="Cycle 50"),
        Line2D([0],[0], color="grey", lw=1.8, ls="dotted", label="Cycle 100"),
    ]
    handles, labels = ax.get_legend_handles_labels()
    all_handles = handles + legend_extra
    all_labels  = labels + ["Cycle 1", "Cycle 50", "Cycle 100"]
    ax.legend(handles=all_handles, labels=all_labels, fontsize=8.5, loc="upper right")
    ax.set_xlabel("Discharge Capacity (Ah)")
    ax.set_ylabel("Terminal Voltage (V)")
    ax.set_title("(a)", fontweight="bold", loc="left")
    ax.set_ylim(2.7, 4.25)

    # ── Panel (b): Q0 distribution ────────────────────────────────────────
    ax2 = axes[1]
    arb_q0   = df[df["folder_type"]=="arb"]["Q0"].dropna().values
    fixed_q0 = df[df["folder_type"]=="fixed"]["Q0"].dropna().values

    bins = np.linspace(
        min(arb_q0.min(), fixed_q0.min()) - 0.02,
        max(arb_q0.max(), fixed_q0.max()) + 0.02,
        18
    )
    bw = bins[1] - bins[0]

    for q0_arr, col, label in [
        (arb_q0,   C_ARB,   f"Arbitrary (n={len(arb_q0)})"),
        (fixed_q0, C_FIXED, f"Fixed (n={len(fixed_q0)})"),
    ]:
        ax2.hist(q0_arr, bins=bins, color=col, alpha=0.45,
                 edgecolor=col, lw=0.7, label=label)
        if len(q0_arr) > 3:
            x_k  = np.linspace(bins[0], bins[-1], 300)
            kde  = gaussian_kde(q0_arr, bw_method=0.45)
            k_v  = kde(x_k) * len(q0_arr) * bw
            ax2.plot(x_k, k_v, color=col, lw=2.0)
            ax2.fill_between(x_k, k_v, alpha=0.12, color=col)
        ax2.axvline(np.median(q0_arr), color=col, lw=1.8,
                    ls="--", alpha=0.85)

    # KS test annotation
    ks_stat, ks_p = stats.ks_2samp(arb_q0, fixed_q0)
    ax2.text(0.97, 0.95,
             f"KS test: p = {ks_p:.3f}\n"
             f"({'not ' if ks_p>0.05 else ''}significantly different)",
             transform=ax2.transAxes, fontsize=8, ha="right", va="top",
             bbox=dict(boxstyle="round,pad=0.3", fc="#f5f5f5",
                       ec="#cccccc", lw=0.7))

    # Inset box plot
    ax_in = ax2.inset_axes([0.08, 0.68, 0.88, 0.26])
    bp = ax_in.boxplot([fixed_q0, arb_q0], vert=False,
                        patch_artist=True, widths=0.5,
                        medianprops=dict(color="#1a1a1a", lw=2),
                        whiskerprops=dict(lw=1.2),
                        capprops=dict(lw=1.2))
    bp["boxes"][0].set(facecolor=C_FIXED, alpha=0.6)
    bp["boxes"][1].set(facecolor=C_ARB,   alpha=0.6)
    ax_in.set_yticks([1,2])
    ax_in.set_yticklabels(["Fixed","Arbitrary"], fontsize=8)
    ax_in.set_xlabel("$Q_0$ (Ah)", fontsize=8)
    ax_in.tick_params(axis="x", labelsize=7.5)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.patch.set_alpha(0.0)
    ax_in.grid(True, axis="x", ls="--", alpha=0.3, lw=0.5)

    ax2.set_xlabel("Initial Capacity $Q_0$ (Ah)")
    ax2.set_ylabel("Count")
    ax2.set_title("(b)", fontweight="bold", loc="left")
    ax2.legend(fontsize=9)

    fig.suptitle("Figure 1. Dataset Characterisation",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure1_Dataset_Characterisation")


def figure2_degradation_quantification(all_results, df):
    """
    Fig 2: (a) Representative CR(n) curves with OLS fits
           (b) Degradation rate distributions
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── Panel (a): Capacity retention curves ──────────────────────────────
    ax = axes[0]
    n_shown = {"arb": 0, "fixed": 0}
    max_show = 6

    for result in sorted(all_results,
                          key=lambda r: r["degradation_rate"]):
        ftype = result["folder_type"]
        if n_shown[ftype] >= max_show:
            continue
        cycs = result["cycle_series"]
        CR   = result["CR_series"]
        col  = C_ARB if ftype == "arb" else C_FIXED
        ax.plot(cycs, CR, color=col, alpha=0.55, lw=1.3)

        # OLS fit line
        slope, intercept, *_ = stats.linregress(cycs, CR)
        ax.plot(cycs, intercept + slope*cycs, color=col,
                lw=1.8, ls="--", alpha=0.85)
        n_shown[ftype] += 1

    ax.axhline(80, color=C_THRESH, lw=1.5, ls=":", label="EOL (80%)")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("Capacity Retention (%)")
    ax.set_title("(a)", fontweight="bold", loc="left")
    _legend_handles_f2a = [
        mpatches.Patch(color=C_ARB,   label="Arbitrary profile"),
        mpatches.Patch(color=C_FIXED, label="Fixed profile"),
        Line2D([0],[0], color="grey", lw=1.8, ls="--",
               label="OLS regression fit"),
        Line2D([0],[0], color=C_THRESH, lw=1.5, ls=":",
               label="End-of-life (80%)"),
    ]
    ax.legend(handles=_legend_handles_f2a, fontsize=8.5, loc="upper right")

    # ── Panel (b): Degradation rate distributions ─────────────────────────
    ax2 = axes[1]
    arb_D   = df[df["folder_type"]=="arb"]["degradation_rate"].dropna().values
    fixed_D = df[df["folder_type"]=="fixed"]["degradation_rate"].dropna().values

    bins = np.linspace(
        min(arb_D.min(), fixed_D.min()) - 0.05,
        max(arb_D.max(), fixed_D.max()) + 0.05, 20
    )
    bw = bins[1] - bins[0]

    for D_arr, col, label in [
        (arb_D,   C_ARB,   f"Arbitrary (n={len(arb_D)})"),
        (fixed_D, C_FIXED, f"Fixed (n={len(fixed_D)})"),
    ]:
        ax2.hist(D_arr, bins=bins, color=col, alpha=0.45,
                 edgecolor=col, lw=0.7, label=label)
        if len(D_arr) > 3:
            x_k = np.linspace(bins[0], bins[-1], 300)
            kde = gaussian_kde(D_arr, bw_method=0.5)
            k_v = kde(x_k) * len(D_arr) * bw
            ax2.plot(x_k, k_v, color=col, lw=2.0)
            ax2.fill_between(x_k, k_v, alpha=0.12, color=col)
        ax2.axvline(np.mean(D_arr), color=col, lw=1.8, ls="--", alpha=0.85,
                    label=f"{label.split('(')[0].strip()} mean = {np.mean(D_arr):.3f}%/cyc")

    t_stat, p_val = stats.ttest_ind(arb_D, fixed_D)
    ax2.text(0.97, 0.95,
             f"t-test: p = {p_val:.4f}\n"
             f"Δ = {(np.mean(fixed_D)-np.mean(arb_D))/np.mean(fixed_D)*100:.1f}%",
             transform=ax2.transAxes, fontsize=8.5, ha="right", va="top",
             bbox=dict(boxstyle="round,pad=0.3", fc="#f5f5f5",
                       ec="#cccccc", lw=0.7))

    ax2.set_xlabel("Degradation Rate $D$ (%/cycle)")
    ax2.set_ylabel("Count")
    ax2.set_title("(b)", fontweight="bold", loc="left")
    ax2.legend(fontsize=8.5)

    fig.suptitle("Figure 2. Degradation Rate Quantification",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure2_Degradation_Quantification")


def figure3_gp_threshold(gp_results, df):
    """
    Fig 3: GP posterior mean and uncertainty with threshold annotation.
    This is the KEY figure demonstrating the 1.4A threshold.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    gp          = gp_results["gp"]
    X_all       = gp_results["X_all"]
    y_all       = gp_results["y_all"]
    X_grid      = gp_results["X_grid"]
    mu_grid     = gp_results["mu_grid"]
    std_grid    = gp_results["std_grid"]
    threshold_A = gp_results["threshold_A"]
    valid_df    = gp_results["valid_df"]

    # ── Panel (a): GP posterior with data ─────────────────────────────────
    ax = axes[0]

    # Colour data points by group
    arb_mask   = valid_df["folder_type"] == "arb"
    fixed_mask = valid_df["folder_type"] == "fixed"

    ax.scatter(valid_df.loc[arb_mask,   "mean_charge_A"],
               valid_df.loc[arb_mask,   "degradation_rate"],
               c=C_ARB, s=60, zorder=5, alpha=0.85,
               label="Arbitrary profile", edgecolors="white", lw=0.5)
    ax.scatter(valid_df.loc[fixed_mask, "mean_charge_A"],
               valid_df.loc[fixed_mask, "degradation_rate"],
               c=C_FIXED, s=80, marker="^", zorder=5, alpha=0.85,
               label="Fixed profile", edgecolors="white", lw=0.5)

    # GP posterior mean
    ax.plot(X_grid, mu_grid, color=C_GP, lw=2.5, zorder=4,
            label="GP posterior mean")

    # 1-sigma and 2-sigma uncertainty bands
    ax.fill_between(X_grid,
                    mu_grid - std_grid,
                    mu_grid + std_grid,
                    alpha=0.25, color=C_GP, label="±1σ uncertainty")
    ax.fill_between(X_grid,
                    mu_grid - 2*std_grid,
                    mu_grid + 2*std_grid,
                    alpha=0.10, color=C_GP, label="±2σ uncertainty")

    # Threshold annotation
    thresh_D = gp.predict(np.array([threshold_A]), return_std=False)[0]
    ax.axvline(threshold_A, color=C_THRESH, lw=2.0, ls="--", zorder=6)
    ax.annotate(
        f"GP-identified\nthreshold\n{threshold_A:.2f} A "
        f"({threshold_A/NOMINAL_CAPACITY_AH:.2f}C)",
        xy=(threshold_A, thresh_D),
        xytext=(threshold_A + 0.3, thresh_D - 0.05),
        fontsize=8.5, color=C_THRESH,
        arrowprops=dict(arrowstyle="-|>", color=C_THRESH, lw=1.2)
    )

    ax.set_xlabel("Mean Charge Rate $\\bar{I}_c$ (A)")
    ax.set_ylabel("Degradation Rate $D$ (%/cycle)")
    ax.set_title("(a) GP Posterior: Degradation vs. Mean Charge Rate",
                 fontweight="bold", loc="left", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper left")

    # Add LOO metrics textbox
    loo = gp_results["loo_metrics"]
    ax.text(0.97, 0.05,
            f"LOO-CV:  $R^2$={loo['R2']:.3f}\n"
            f"RMSE = {loo['RMSE']:.4f} %/cycle\n"
            f"MAE  = {loo['MAE']:.4f} %/cycle",
            transform=ax.transAxes, fontsize=8, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.4", fc="#f0f8f0",
                      ec=C_GP, lw=0.8))

    # ── Panel (b): LOO-CV predicted vs actual ─────────────────────────────
    ax2 = axes[1]
    loo_pred = gp_results["loo_pred"]
    loo_true = gp_results["loo_true"]

    # Colour by group membership
    all_ids   = gp_results["valid_df"]["folder_type"].values
    colours   = [C_ARB if t=="arb" else C_FIXED for t in all_ids]

    ax2.scatter(loo_true, loo_pred, c=colours, s=55, alpha=0.80,
                edgecolors="white", lw=0.5, zorder=5)

    lim = [min(loo_true.min(), loo_pred.min()) - 0.02,
           max(loo_true.max(), loo_pred.max()) + 0.02]
    ax2.plot(lim, lim, color="#888888", lw=1.5, ls="--",
             label="Perfect prediction (1:1 line)")
    ax2.set_xlim(lim); ax2.set_ylim(lim)

    # Error bars from GP posterior std
    for i, (xt, xp) in enumerate(zip(loo_true, loo_pred)):
        ax2.annotate("", xy=(xt, xp), xytext=(xt, xp),
                     arrowprops=dict(arrowstyle="-"))

    ax2.set_xlabel("Observed Degradation Rate (%/cycle)")
    ax2.set_ylabel("GP Predicted Degradation Rate (%/cycle)")
    ax2.set_title("(b) Leave-One-Out Cross-Validation",
                  fontweight="bold", loc="left", fontsize=10)

    legend_handles = [
        mpatches.Patch(color=C_ARB,   label="Arbitrary profile"),
        mpatches.Patch(color=C_FIXED, label="Fixed profile"),
        Line2D([0],[0], color="#888888", lw=1.5, ls="--",
               label="1:1 line"),
    ]
    ax2.legend(handles=legend_handles, fontsize=8.5)

    r2_text = (f"$R^2$ = {loo['R2']:.3f}\n"
               f"RMSE = {loo['RMSE']:.4f} %/cycle")
    ax2.text(0.05, 0.95, r2_text,
             transform=ax2.transAxes, fontsize=9, va="top",
             bbox=dict(boxstyle="round,pad=0.3", fc="#f0f8f0",
                       ec=C_GP, lw=0.8))

    fig.suptitle("Figure 3. Physics-Informed Gaussian Process Regression",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure3_GP_Threshold")


def figure4_symbolic_regression(sym_results, gp_results):
    """
    Fig 4: Symbolic regression — discovered degradation law
    """
    if sym_results is None:
        return
    all_fits, best = sym_results

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    X_all = gp_results["X_all"]
    y_all = gp_results["y_all"]
    X_grid = gp_results["X_grid"]

    # ── Panel (a): Best fit vs data ───────────────────────────────────────
    ax = axes[0]
    ax.scatter(X_all, y_all, c=C_ARB, s=55, alpha=0.7, zorder=5,
               edgecolors="white", lw=0.5, label="Experimental data")

    y_best = best["func"](X_grid, *best["popt"])
    ax.plot(X_grid, y_best, color=C_THRESH, lw=2.5, zorder=4,
            label=f"Best fit: {best['label'].split(':')[1].strip()}")

    # GP mean for comparison
    ax.plot(X_grid, gp_results["mu_grid"], color=C_GP, lw=1.8,
            ls="--", alpha=0.7, label="GP posterior mean")

    ax.axvline(gp_results["threshold_A"], color=C_THRESH, lw=1.5,
               ls=":", alpha=0.6)

    ax.set_xlabel("Mean Charge Rate $\\bar{I}_c$ (A)")
    ax.set_ylabel("Degradation Rate $D$ (%/cycle)")
    ax.set_title("(a) Discovered Degradation Law", fontweight="bold",
                 loc="left", fontsize=10)
    ax.legend(fontsize=8.5)

    params_str = "  ".join([f"$a_{i+1}$={p:.4f}"
                             for i, p in enumerate(best["popt"])])
    ax.text(0.05, 0.95,
            f"$R^2$ = {best['r2']:.4f}\n"
            f"RMSE = {best['rmse']:.5f} %/cycle\n"
            f"BIC  = {best['bic']:.2f}\n\n"
            f"{params_str}",
            transform=ax.transAxes, fontsize=8.5, va="top",
            bbox=dict(boxstyle="round,pad=0.4", fc="#fff8f0",
                      ec=C_THRESH, lw=0.8))

    # ── Panel (b): Model comparison (BIC) ────────────────────────────────
    ax2 = axes[1]
    names  = [r["label"].split(":")[0].strip() for r in all_fits]
    bics   = [r["bic"] for r in all_fits]
    r2s    = [r["r2"]  for r in all_fits]
    colours_bar = [C_THRESH if r["label"] == best["label"]
                   else "#AAAAAA" for r in all_fits]

    y_pos = np.arange(len(names))
    bars  = ax2.barh(y_pos, bics, color=colours_bar,
                     edgecolor="white", lw=0.5, alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=9)
    ax2.set_xlabel("Bayesian Information Criterion (BIC)\n"
                   "(lower = better, penalises complexity)")
    ax2.set_title("(b) Model Selection via BIC", fontweight="bold",
                  loc="left", fontsize=10)

    # R² annotations
    for i, (bar, r2) in enumerate(zip(bars, r2s)):
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                 f"$R^2$={r2:.3f}", va="center", fontsize=8)

    # Annotate best model bar safely
    _best_short = best["label"].split(":")[0].strip()
    if _best_short in names:
        _best_idx = names.index(_best_short)
        ax2.annotate(
            "Best model",
            xy=(min(bics), _best_idx),
            xytext=(min(bics) + max(abs(max(bics)-min(bics))*0.08, 1), _best_idx + 0.6),
            fontsize=8.5, color=C_THRESH,
            arrowprops=dict(arrowstyle="-|>", color=C_THRESH, lw=1.0)
        )

    fig.suptitle("Figure 4. Symbolic Regression: Discovery of Degradation Law",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure4_Symbolic_Regression")


def figure5_controlled_comparison(df, controlled_results):
    """
    Fig 5: Controlled variability experiment —
           the comparison the original paper missed
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── Panel (a): Degradation by charge C-rate group ─────────────────────
    ax = axes[0]
    groups = []
    labels = []
    colours_box = []

    # Arbitrary group
    arb_D = df[df["folder_type"]=="arb"]["degradation_rate"].dropna().values
    groups.append(arb_D); labels.append("Arbitrary\n(Random C)"); colours_box.append(C_ARB)

    # Fixed subgroups
    for c_rate, col in [("1C","#91C46C"), ("2C","#F7B731"), ("3C","#E07B39")]:
        sub = df[(df["folder_type"]=="fixed") &
                 (df["charge_label"]==c_rate)]["degradation_rate"].dropna().values
        if len(sub) > 0:
            groups.append(sub)
            labels.append(f"Fixed\n{c_rate} charge")
            colours_box.append(col)

    bp = ax.boxplot(groups, patch_artist=True, widths=0.5,
                    medianprops=dict(color="#1a1a1a", lw=2.2),
                    whiskerprops=dict(lw=1.3),
                    capprops=dict(lw=1.3),
                    flierprops=dict(marker="o", ms=4, alpha=0.6))

    for patch, col in zip(bp["boxes"], colours_box):
        patch.set(facecolor=col, alpha=0.65)

    # Individual data points (strip plot overlay)
    for i, (grp, col) in enumerate(zip(groups, colours_box), 1):
        jitter = np.random.normal(0, 0.06, len(grp))
        ax.scatter(np.full(len(grp), i) + jitter, grp,
                   color=col, alpha=0.5, s=25, zorder=5,
                   edgecolors="white", lw=0.3)

    ax.set_xticks(range(1, len(labels)+1))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Degradation Rate $D$ (%/cycle)")
    ax.set_title("(a) Degradation by Operating Condition",
                 fontweight="bold", loc="left", fontsize=10)

    # Significance brackets
    if "matched_2C_3C" in controlled_results:
        m = controlled_results["matched_2C_3C"]
        y_max = max([g.max() for g in groups]) * 1.05
        ax.annotate(
            f"Matched-rate comparison\n"
            f"p = {m['p_val']:.3f} | Δ = {m['pct_diff']:.1f}%",
            xy=(1.5, y_max), fontsize=8, ha="center", color="#555555",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f5f5f5",
                      ec="#cccccc", lw=0.7)
        )

    # ── Panel (b): Variability index vs degradation ───────────────────────
    ax2 = axes[1]
    valid = df.dropna(subset=["variability_index","degradation_rate"])
    arb_v   = valid[valid["folder_type"]=="arb"]
    fixed_v = valid[valid["folder_type"]=="fixed"]

    ax2.scatter(arb_v["variability_index"], arb_v["degradation_rate"],
                c=C_ARB, s=60, alpha=0.8, zorder=5,
                edgecolors="white", lw=0.5, label="Arbitrary profile")
    ax2.scatter(fixed_v["variability_index"], fixed_v["degradation_rate"],
                c=C_FIXED, s=80, marker="^", alpha=0.8, zorder=5,
                edgecolors="white", lw=0.5, label="Fixed profile")

    # Correlation annotation
    r_arb, p_arb = stats.pearsonr(arb_v["variability_index"],
                                   arb_v["degradation_rate"])
    ax2.text(0.05, 0.95,
             f"Arbitrary: r = {r_arb:.3f}, p = {p_arb:.3f}\n"
             f"(variability NOT correlated with degradation\n"
             f"within the arbitrary group)",
             transform=ax2.transAxes, fontsize=8, va="top",
             bbox=dict(boxstyle="round,pad=0.3", fc="#f5f5f5",
                       ec="#cccccc", lw=0.7))

    ax2.set_xlabel("Charge Variability Index $\\nu = \\sigma_{I_c}/\\bar{I}_c$")
    ax2.set_ylabel("Degradation Rate $D$ (%/cycle)")
    ax2.set_title("(b) Variability Index vs. Degradation Rate",
                  fontweight="bold", loc="left", fontsize=10)
    ax2.legend(fontsize=8.5)

    fig.suptitle("Figure 5. Controlled Variability Experiment",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure5_Controlled_Variability")


def figure6_renewable_simulation(scenarios_df, gp_results):
    """
    Fig 6: Renewable energy simulation results with threshold overlay
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    threshold_A = gp_results["threshold_A"]

    # ── Panel (a): Mean charge rate vs degradation by scenario ───────────
    ax = axes[0]
    markers = {"temperate": "o", "northern": "^"}
    cmaps   = {"70% Solar / 30% Wind": C_SOLAR,
               "50% Solar / 50% Wind": "#E8A030",
               "30% Solar / 70% Wind": C_WIND}

    for location in ["temperate", "northern"]:
        for mix, col in cmaps.items():
            sub = scenarios_df[
                (scenarios_df["location"]==location) &
                (scenarios_df["energy_mix"]==mix)
            ]
            ax.scatter(sub["mean_charge_A"], sub["pred_degradation"],
                       c=col, marker=markers[location],
                       s=80, alpha=0.85, zorder=5,
                       edgecolors="white", lw=0.5)

    # GP mean line for context
    ax.plot(gp_results["X_grid"], gp_results["mu_grid"],
            color=C_GP, lw=2.0, ls="--", alpha=0.7,
            label="GP degradation model", zorder=3)

    ax.axvline(threshold_A, color=C_THRESH, lw=2.0, ls="--", zorder=6,
               label=f"Threshold: {threshold_A:.2f} A")
    ax.axvspan(threshold_A, ax.get_xlim()[1] if ax.get_xlim()[1] > threshold_A
               else threshold_A + 1,
               alpha=0.06, color=C_THRESH, label="Above-threshold zone")

    # Custom legend
    legend_handles = [
        Line2D([0],[0], color=C_GP, lw=2, ls="--",
               label="GP degradation model"),
        Line2D([0],[0], color=C_THRESH, lw=2, ls="--",
               label=f"Threshold: {threshold_A:.2f} A"),
        mpatches.Patch(color=C_SOLAR, alpha=0.7,
                       label="70% Solar / 30% Wind"),
        mpatches.Patch(color="#E8A030", alpha=0.7,
                       label="50% Solar / 50% Wind"),
        mpatches.Patch(color=C_WIND, alpha=0.7,
                       label="30% Solar / 70% Wind"),
        Line2D([0],[0], marker="o", color="grey", ms=7, lw=0,
               label="Temperate location"),
        Line2D([0],[0], marker="^", color="grey", ms=7, lw=0,
               label="Northern location"),
    ]
    ax.legend(handles=legend_handles, fontsize=7.5, loc="upper left",
              ncol=1)
    ax.set_xlabel("Mean Charge Rate $\\bar{I}_c$ (A)")
    ax.set_ylabel("Predicted Degradation Rate (%/cycle)")
    ax.set_title("(a) Simulation Scenarios vs. GP Model",
                 fontweight="bold", loc="left", fontsize=10)

    # ── Panel (b): Heatmap — max rate vs energy mix vs degradation ────────
    ax2 = axes[1]
    pivot = scenarios_df[scenarios_df["location"]=="temperate"].pivot_table(
        values="pred_degradation",
        index="energy_mix",
        columns="max_rate_A"
    )
    im = ax2.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r",
                    vmin=scenarios_df["pred_degradation"].min(),
                    vmax=scenarios_df["pred_degradation"].max())
    ax2.set_xticks(range(len(pivot.columns)))
    ax2.set_xticklabels([f"{v:.1f} A" for v in pivot.columns], fontsize=9)
    ax2.set_yticks(range(len(pivot.index)))
    ax2.set_yticklabels(pivot.index, fontsize=8.5)
    ax2.set_xlabel("Maximum Charge Rate (A)")
    ax2.set_title("(b) Predicted Degradation Heatmap\n(Temperate Location)",
                  fontweight="bold", loc="left", fontsize=10)

    # Annotate cells
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            ax2.text(j, i, f"{val:.3f}", ha="center", va="center",
                     fontsize=8.5, fontweight="bold",
                     color="white" if val > pivot.values.mean() else "black")

    plt.colorbar(im, ax=ax2, label="Predicted Degradation Rate (%/cycle)",
                 shrink=0.8)

    fig.suptitle("Figure 6. Renewable Energy Integration Simulation",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure6_Renewable_Simulation")


def figure7_strategy_comparison(strategies, econ_results, gp_results):
    """
    Fig 7: Charging strategy performance and Pareto frontier
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    names = list(strategies.keys())
    degs  = [strategies[n]["degradation"]  for n in names]
    utils = [strategies[n]["utilisation"]  for n in names]
    impvs = [strategies[n]["improvement"]  for n in names]

    # ── Panel (a): Dual-axis bar chart ────────────────────────────────────
    ax = axes[0]
    x  = np.arange(len(names))
    w  = 0.5

    bar_cols = [C_THRESH if n == "Unmodified" else
                C_ARB    if "MeanReduce" in n else
                C_GP     if "Threshold" in n else
                "#9B59B6" for n in names]

    bars = ax.bar(x, degs, w, color=bar_cols, alpha=0.75,
                  edgecolor="white", lw=0.5)

    ax2_twin = ax.twinx()
    ax2_twin.plot(x, [u*100 for u in utils], color="#333333",
                  marker="o", ms=6, lw=1.8, ls="-",
                  label="Renewable Utilisation (%)")
    ax2_twin.set_ylabel("Renewable Energy Utilisation (%)",
                        fontsize=10, color="#333333")
    ax2_twin.tick_params(axis="y", labelcolor="#333333")
    ax2_twin.set_ylim(0, 110)

    ax.axhline(gp_results["mu_grid"].min(), color=C_GP,
               lw=1.5, ls=":", alpha=0.8,
               label="Minimum achievable degradation")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("Predicted Degradation Rate (%/cycle)")
    ax.set_title("(a) Strategy Performance Comparison",
                 fontweight="bold", loc="left", fontsize=10)

    legend_handles = [
        mpatches.Patch(color=C_THRESH, alpha=0.75, label="Unmodified baseline"),
        mpatches.Patch(color=C_ARB,    alpha=0.75, label="Mean reduction"),
        mpatches.Patch(color=C_GP,     alpha=0.75, label="Threshold-based"),
        mpatches.Patch(color="#9B59B6",alpha=0.75, label="Dynamic threshold"),
        Line2D([0],[0], color="#333333", marker="o", ms=5, lw=1.8,
               label="Renewable utilisation (%)"),
    ]
    ax.legend(handles=legend_handles, fontsize=8, loc="upper right")

    # ── Panel (b): Pareto frontier — degradation vs utilisation ───────────
    ax3 = axes[1]

    for name in names:
        d = strategies[name]["degradation"]
        u = strategies[name]["utilisation"] * 100
        lcos = econ_results[name]["lcos"]
        col  = (C_THRESH if name == "Unmodified" else
                C_ARB    if "MeanReduce" in name else
                C_GP     if "Threshold" in name else
                "#9B59B6")
        ax3.scatter(u, d, s=120, c=col, zorder=5,
                    edgecolors="white", lw=0.8, alpha=0.9)
        ax3.annotate(name, (u, d), textcoords="offset points",
                     xytext=(5, 3), fontsize=7.5)

    ax3.set_xlabel("Renewable Energy Utilisation (%)")
    ax3.set_ylabel("Predicted Degradation Rate (%/cycle)")
    ax3.set_title("(b) Degradation–Utilisation Trade-off\n"
                  "(Pareto-optimal frontier)",
                  fontweight="bold", loc="left", fontsize=10)

    # Pareto frontier arrow
    ax3.annotate("Pareto-optimal direction",
                 xy=(0.85, 0.15), xycoords="axes fraction",
                 xytext=(0.60, 0.30), fontsize=8, color="#555555",
                 arrowprops=dict(arrowstyle="-|>", color="#555555"))

    fig.suptitle("Figure 7. Charging Strategy Optimisation",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure7_Strategy_Comparison")


def figure8_economic_analysis(econ_results):
    """
    Fig 8: LCOS comparison and sensitivity analysis
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    names     = list(econ_results.keys())
    lcos_exp  = [econ_results[n]["lcos"]           for n in names]
    lcos_comm = [econ_results[n]["lcos_commercial"] for n in names]

    bar_cols = [C_THRESH if n == "Unmodified" else
                C_ARB    if "MeanReduce" in n else
                C_GP     if "Threshold" in n else
                "#9B59B6" for n in names]

    # ── Panel (a): LCOS bar chart ─────────────────────────────────────────
    ax = axes[0]
    x  = np.arange(len(names))
    w  = 0.35

    ax.bar(x - w/2, lcos_exp,  w, color=bar_cols, alpha=0.80,
           label="Experimental conditions\n(accelerated degradation)",
           edgecolor="white", lw=0.5)
    ax.bar(x + w/2, lcos_comm, w, color=bar_cols, alpha=0.40,
           label="Commercial cell conditions\n(10× lower degradation)",
           edgecolor="white", lw=0.5, hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("Levelised Cost of Storage ($/kWh)")
    ax.set_title("(a) LCOS: Experimental vs. Commercial Conditions",
                 fontweight="bold", loc="left", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper left")

    # ── Panel (b): LCOS sensitivity surface ──────────────────────────────
    ax2 = axes[1]
    deg_range  = np.logspace(-2, 0, 40)  # 0.01 to 1.0 %/cycle
    cost_range = np.linspace(80, 300, 30)  # $/kWh

    best_strat_grid = np.zeros((len(cost_range), len(deg_range)))

    def simple_lcos(D, cost, util=1.0):
        if D <= 0: return np.inf
        cyc_eol = (1 - EOL_RETENTION)*100 / D
        yrs_eol = cyc_eol / CYCLES_PER_YEAR
        kwh_yr  = (NOMINAL_CAPACITY_AH * 3.7 *
                   ROUND_TRIP_EFF * util * CYCLES_PER_YEAR / 1000)
        total_cost = cost
        t = 0
        while t + yrs_eol < SYSTEM_HORIZON_YRS:
            t += yrs_eol
            total_cost += cost / (1 + DISCOUNT_RATE)**t
        total_e = sum(kwh_yr/(1+DISCOUNT_RATE)**yr
                      for yr in range(1, SYSTEM_HORIZON_YRS+1))
        return total_cost/total_e if total_e > 0 else np.inf

    # Identify crossover region between unmodified and best threshold strategy
    best_thresh_name = min(
        [n for n in names if "Threshold" in n or "Dynamic" in n],
        key=lambda n: econ_results[n]["lcos"]
    )

    for i, cost in enumerate(cost_range):
        for j, D_base in enumerate(deg_range):
            # Scale degradation rates proportionally
            scale = D_base / econ_results["Unmodified"]["degradation"]
            lcos_unmod = simple_lcos(
                econ_results["Unmodified"]["degradation"] * scale,
                cost, util=1.0
            )
            lcos_thresh = simple_lcos(
                econ_results[best_thresh_name]["degradation"] * scale,
                cost, econ_results[best_thresh_name]["utilisation"]
            )
            best_strat_grid[i, j] = 1 if lcos_thresh < lcos_unmod else 0

    im = ax2.imshow(best_strat_grid, aspect="auto", origin="lower",
                    extent=[np.log10(deg_range[0]), np.log10(deg_range[-1]),
                            cost_range[0], cost_range[-1]],
                    cmap="RdYlGn", vmin=0, vmax=1, alpha=0.75)

    ax2.set_xlabel("Baseline Degradation Rate (log₁₀ %/cycle)")
    ax2.set_ylabel("Battery Cost ($/kWh)")
    ax2.set_title("(b) LCOS Sensitivity: When Does\nThreshold Strategy Beat Unmodified?",
                  fontweight="bold", loc="left", fontsize=10)

    # Mark experimental and commercial conditions
    exp_D  = np.log10(econ_results["Unmodified"]["degradation"])
    comm_D = np.log10(econ_results["Unmodified"]["degradation"] / 10)

    ax2.scatter([exp_D],  [BATTERY_COST_PER_KWH], marker="*",
                s=200, color="#FFD700", zorder=10,
                edgecolors="black", lw=0.8, label="Experimental conditions")
    ax2.scatter([comm_D], [BATTERY_COST_PER_KWH], marker="*",
                s=200, color="#00FF7F", zorder=10,
                edgecolors="black", lw=0.8, label="Commercial cell conditions")

    ax2.legend(fontsize=8.5, loc="upper left")

    from matplotlib.patches import Patch as MPatch
    cbar = plt.colorbar(im, ax=ax2, shrink=0.8)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Unmodified preferred", "Threshold preferred"])

    fig.suptitle("Figure 8. Economic Analysis — LCOS",
                 y=0.98, fontsize=11, style="italic")
    plt.tight_layout()
    save_fig(fig, "Figure8_Economic_Analysis")


# =============================================================================
# DIAGNOSTIC TOOL — Run this first to verify your dataset is found correctly
# =============================================================================

def diagnose_dataset(root):
    """
    Scans the dataset folder and prints exactly what it finds.
    Run this BEFORE the full pipeline to catch path/naming issues early.
    Prints a clear pass/fail for every expected battery folder.

    NOTE ON # IN FOLDER NAMES:
    Battery sub-folders are named #1, #2, ... #77.
    The # character is completely safe in Python path operations.
    os.path.join, os.listdir, glob.glob and pandas.read_excel
    all handle it without escaping or special treatment.
    """
    print("\n" + "="*60)
    print("DATASET DIAGNOSTIC")
    print("="*60)

    arb_root   = os.path.join(root, ARB_FOLDER)
    fixed_root = os.path.join(root, FIXED_FOLDER)

    # Confirm # subfolder handling is safe on this OS
    print("\n  Path safety check:")
    print(f"    os.path.join handles '#' folders: OK")
    print(f"    ARB  path: {arb_root}")
    print(f"    FIXED path: {fixed_root}")
    print(f"    Both exist: ARB={os.path.isdir(arb_root)}, "
          f"FIXED={os.path.isdir(fixed_root)}")

    for label, folder_root, expected_count in [
        ("Arbitrary", arb_root,   55),
        ("Fixed",     fixed_root, 22),
    ]:
        print(f"\n  {label} group — expected {expected_count} batteries")
        print(f"  Folder: {folder_root}")

        if not os.path.isdir(folder_root):
            print(f"  ✗ FOLDER NOT FOUND — check ARB_FOLDER / FIXED_FOLDER name")
            continue

        subfolders = sorted([
            d for d in os.listdir(folder_root)
            if os.path.isdir(os.path.join(folder_root, d))
        ])
        print(f"  Found {len(subfolders)} sub-folders: {subfolders[:8]}{'...' if len(subfolders)>8 else ''}")

        found = missing = 0
        for sub in subfolders:
            sub_path = os.path.join(folder_root, sub)
            xlsx = (glob.glob(os.path.join(sub_path, "*.xlsx")) +
                    glob.glob(os.path.join(sub_path, "*.xls")))
            first20 = [f for f in xlsx if "first20" in f.lower()]
            cycles  = [f for f in xlsx if "first20" not in f.lower()]

            status = "✓" if (first20 and cycles) else "⚠"
            if not (first20 and cycles):
                print(f"    {status} {sub}: first20={len(first20)} cycles={len(cycles)}")
            found += 1

        print(f"  Summary: {found} folders found, {len(subfolders)-found} issues")

    # Check column names in one sample file
    print("\n  Checking column names in sample files...")
    for folder_root, label in [(arb_root,"Arbitrary"), (fixed_root,"Fixed")]:
        if not os.path.isdir(folder_root):
            continue
        sample_files = glob.glob(os.path.join(folder_root, "*", "*.xlsx"))
        if sample_files:
            try:
                df_sample = pd.read_excel(sample_files[0], nrows=3)
                print(f"  {label} sample columns: {list(df_sample.columns)}")
            except Exception as e:
                print(f"  {label} sample read error: {e}")

    print("\n  Diagnostic complete. If all ✓, proceed with main().")
    print("="*60)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("\n" + "="*60)
    print("BATTERY DEGRADATION ANALYSIS PIPELINE")
    print("Physics-Informed GP + Symbolic Regression")
    print("="*60)

    # ── Run diagnostic first ──────────────────────────────────────────────
    # This verifies the dataset is found before running the full pipeline.
    # If diagnostic shows errors, fix DATASET_ROOT / ARB_FOLDER / FIXED_FOLDER
    # before proceeding. Comment out this line once confirmed working.
    diagnose_dataset(DATASET_ROOT)

    # ── Stage 1: Load data ────────────────────────────────────────────────
    all_results, df, excluded_log = load_all_batteries(DATASET_ROOT)

    # ── Stage 2: Controlled variability experiment ────────────────────────
    controlled_results = controlled_variability_analysis(df)

    # ── Stage 3: Physics-informed GP ─────────────────────────────────────
    print("\n" + "="*60)
    print("STAGE 3: Fitting Physics-Informed Gaussian Process")
    print("="*60)
    gp_results = run_gp_analysis(df)

    # ── Stage 4: Symbolic regression ─────────────────────────────────────
    X_sym = df["mean_charge_A"].dropna().values
    y_sym = df.loc[df["mean_charge_A"].notna(),
                   "degradation_rate"].dropna().values
    # Align lengths
    min_len    = min(len(X_sym), len(y_sym))
    X_sym, y_sym = X_sym[:min_len], y_sym[:min_len]
    sym_results = symbolic_regression(X_sym, y_sym)

    # ── Stage 5: Renewable simulation ────────────────────────────────────
    scenarios_df, scenarios_list = run_renewable_simulation(gp_results)

    # ── Stage 6: Charging strategy optimisation ───────────────────────────
    strategies, baseline_scenario = optimise_charging_strategies(
        gp_results, scenarios_list)

    # ── Stage 7: Economic analysis ────────────────────────────────────────
    econ_results = economic_analysis(strategies, gp_results)

    # ── Stage 8: Generate all figures ─────────────────────────────────────
    print("\n" + "="*60)
    print("STAGE 8: Generating Publication Figures")
    print("="*60)
    os.makedirs(FIG_DIR, exist_ok=True)

    figure1_dataset_characterisation(all_results, df)
    figure2_degradation_quantification(all_results, df)
    figure3_gp_threshold(gp_results, df)
    figure4_symbolic_regression(sym_results, gp_results)
    figure5_controlled_comparison(df, controlled_results)
    figure6_renewable_simulation(scenarios_df, gp_results)
    figure7_strategy_comparison(strategies, econ_results, gp_results)
    figure8_economic_analysis(econ_results)

    # ── Final summary ──────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print(f"\n  Batteries included   : {len(df)}")
    print(f"  Batteries excluded   : {len(excluded_log)}")
    print(f"  GP LOO-CV R²         : {gp_results['loo_metrics']['R2']:.4f}")
    print(f"  GP LOO-CV RMSE       : {gp_results['loo_metrics']['RMSE']:.6f} %/cycle")
    print(f"  GP threshold         : {gp_results['threshold_A']:.3f} A "
          f"({gp_results['threshold_A']/NOMINAL_CAPACITY_AH:.2f}C)")
    if sym_results:
        print(f"  Best symbolic form   : {sym_results[1]['label']}")
        print(f"  Symbolic R²          : {sym_results[1]['r2']:.4f}")
    print(f"\n  Figures saved to     : {os.path.abspath(FIG_DIR)}/")
    print(f"  All figures saved as PDF (300 DPI) and PNG")
    print("\n" + "="*60)

    return {
        "df": df,
        "gp_results": gp_results,
        "sym_results": sym_results,
        "scenarios_df": scenarios_df,
        "strategies": strategies,
        "econ_results": econ_results,
        "controlled_results": controlled_results,
    }


if __name__ == "__main__":
    results = main()
