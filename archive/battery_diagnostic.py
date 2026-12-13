"""
=============================================================================
Battery Data Diagnostic — Current Extraction & Degradation Driver Analysis
=============================================================================
Runs THREE investigations:

  DIAG 1: Raw current profile plots for 2 batteries
          → Are we reading Current(A) correctly?
          → Is the sign convention what we expect?

  DIAG 2: Multivariate correlation analysis
          → What actually predicts degradation rate?
          → Q0, discharge rate, charge rate, cycle count?

  DIAG 3: Q0 vs degradation scatter
          → Is manufacturing variability the dominant driver?

Set DATASET_ROOT and run:  python battery_diagnostic.py
=============================================================================
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

# =============================================================================
# USER CONFIGURATION — same as main pipeline
# =============================================================================

DATASET_ROOT = r"C:\BatteryStrorage\BatteryDataSet"   # <- SET YOUR PATH
ARB_FOLDER   = "Cycled_with_Arbitrary_Uses_Profiles"
FIXED_FOLDER = "Cycled_with_Fixed_Current_Profiles"

FIG_DIR = "./figures_diagnostic"
os.makedirs(FIG_DIR, exist_ok=True)

# Battery IDs to use for raw profile plots
# Pick one arbitrary and one fixed that both loaded successfully
DIAG_ARB_ID   = 1    # arbitrary battery to inspect
DIAG_FIXED_ID = 44   # fixed 1C/2C battery (lowest degradation in dataset)
DIAG_FIXED_ID2 = 6   # fixed 3C/3C battery (highest charge rate)

NOMINAL_CAPACITY_AH = 1.361

# =============================================================================
# HELPERS
# =============================================================================

def load_all_xlsx(root, folder, battery_id):
    """Load and concatenate both Excel files for one battery."""
    bdir = os.path.join(root, folder, f"#{battery_id}")
    files = (glob.glob(os.path.join(bdir, "*.xlsx")) +
             glob.glob(os.path.join(bdir, "*.xls")))
    if not files:
        print(f"  No files found for #{battery_id} in {folder}")
        return None
    parts = []
    for fp in sorted(files):
        try:
            df = pd.read_excel(fp)
            df.columns = df.columns.str.strip()
            parts.append(df)
            print(f"  Loaded {os.path.basename(fp)}: "
                  f"{len(df)} rows, cols={list(df.columns)}")
        except Exception as e:
            print(f"  Error loading {fp}: {e}")
    if not parts:
        return None
    data = pd.concat(parts, ignore_index=True)
    for col in ["Current(A)", "Capacity(Ah)", "Voltage(V)", "Cycle_Index"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Cycle_Index"])
    data["Cycle_Index"] = data["Cycle_Index"].astype(int)
    data = data.sort_values(["Cycle_Index", "Test_Time(s)"
                              if "Test_Time(s)" in data.columns
                              else "Cycle_Index"]).reset_index(drop=True)
    return data


def summarise_current(data, battery_id):
    """Print current statistics to understand sign convention."""
    if data is None:
        return
    cur = data["Current(A)"].dropna()
    cap = data["Capacity(Ah)"].dropna()
    print(f"\n  Battery #{battery_id} current summary:")
    print(f"    Total rows       : {len(data)}")
    print(f"    Current range    : [{cur.min():.3f}, {cur.max():.3f}] A")
    print(f"    Current > 0      : {(cur > 0.05).sum()} rows "
          f"({(cur > 0.05).mean()*100:.1f}%)")
    print(f"    Current < 0      : {(cur < -0.05).sum()} rows "
          f"({(cur < -0.05).mean()*100:.1f}%)")
    print(f"    |Current| ~ 0    : {(cur.abs() < 0.05).sum()} rows "
          f"({(cur.abs() < 0.05).mean()*100:.1f}%)")
    print(f"    Capacity range   : [{cap.min():.3f}, {cap.max():.3f}] Ah")
    print(f"    Unique cycles    : {data['Cycle_Index'].nunique()}")
    print(f"    Cycles range     : [{data['Cycle_Index'].min()}, "
          f"{data['Cycle_Index'].max()}]")

    # Check a single cycle in detail
    sample_cycle = data["Cycle_Index"].median()
    cyc_data = data[data["Cycle_Index"] == int(sample_cycle)]
    cyc_cur  = cyc_data["Current(A)"].dropna()
    print(f"\n    Sample cycle {int(sample_cycle)} current:")
    print(f"      Range: [{cyc_cur.min():.3f}, {cyc_cur.max():.3f}] A")
    print(f"      Mean : {cyc_cur.mean():.3f} A")
    print(f"      Rows : {len(cyc_data)}")


# =============================================================================
# DIAG 1: RAW CURRENT & VOLTAGE PROFILES
# =============================================================================

def diag1_raw_profiles():
    """
    Plot raw Current(A) and Voltage(V) vs time for the first 3 cycles
    and cycles 10, 50 for two batteries.
    This tells us immediately:
      - Sign convention (positive = charge or discharge?)
      - Whether current magnitudes match expected C-rates
      - Whether Capacity(Ah) resets each cycle or accumulates
    """
    print("\n" + "="*60)
    print("DIAG 1: Raw Current & Voltage Profiles")
    print("="*60)

    batteries_to_plot = [
        (DIAG_ARB_ID,    ARB_FOLDER,   "Arbitrary"),
        (DIAG_FIXED_ID,  FIXED_FOLDER, "Fixed 1C/2C"),
        (DIAG_FIXED_ID2, FIXED_FOLDER, "Fixed 3C/3C"),
    ]

    fig = plt.figure(figsize=(18, 12))
    gs  = gridspec.GridSpec(3, 3, figure=fig,
                            hspace=0.45, wspace=0.35,
                            left=0.07, right=0.97,
                            top=0.93, bottom=0.07)

    for row_idx, (bid, folder, label) in enumerate(batteries_to_plot):
        print(f"\n  Loading #{bid} ({label})...")
        data = load_all_xlsx(DATASET_ROOT, folder, bid)
        if data is None:
            continue
        summarise_current(data, bid)

        cycles_to_show = sorted(data["Cycle_Index"].unique())[:5]

        # ── Current vs row index (col 0) ──────────────────────────────────
        ax0 = fig.add_subplot(gs[row_idx, 0])
        colors = plt.cm.viridis(np.linspace(0, 1, len(cycles_to_show)))
        for cyc, col in zip(cycles_to_show, colors):
            cyc_data = data[data["Cycle_Index"] == cyc].reset_index(drop=True)
            if len(cyc_data) < 3:
                continue
            ax0.plot(cyc_data.index, cyc_data["Current(A)"],
                     color=col, lw=1.2, alpha=0.85, label=f"Cycle {cyc}")
        ax0.axhline(0, color="black", lw=0.8, ls="--")
        ax0.set_xlabel("Row index within cycle")
        ax0.set_ylabel("Current (A)")
        ax0.set_title(f"#{bid} {label}\nCurrent profile (first 5 cycles)",
                      fontsize=9, fontweight="bold")
        ax0.legend(fontsize=7, loc="best")

        # ── Voltage vs Capacity (col 1) ───────────────────────────────────
        ax1 = fig.add_subplot(gs[row_idx, 1])
        for cyc, col in zip(cycles_to_show, colors):
            cyc_data = data[data["Cycle_Index"] == cyc].reset_index(drop=True)
            if "Capacity(Ah)" not in cyc_data.columns:
                continue
            cap = cyc_data["Capacity(Ah)"]
            vlt = cyc_data["Voltage(V)"]
            ax1.plot(cap, vlt, color=col, lw=1.2, alpha=0.85,
                     label=f"Cycle {cyc}")
        ax1.set_xlabel("Capacity (Ah)")
        ax1.set_ylabel("Voltage (V)")
        ax1.set_title(f"#{bid} {label}\nVoltage–Capacity",
                      fontsize=9, fontweight="bold")
        ax1.legend(fontsize=7, loc="best")

        # ── Capacity(Ah) vs row index — check reset vs cumulative (col 2) ─
        ax2 = fig.add_subplot(gs[row_idx, 2])
        for cyc, col in zip(cycles_to_show, colors):
            cyc_data = data[data["Cycle_Index"] == cyc].reset_index(drop=True)
            if "Capacity(Ah)" not in cyc_data.columns:
                continue
            ax2.plot(cyc_data.index, cyc_data["Capacity(Ah)"],
                     color=col, lw=1.2, alpha=0.85, label=f"Cycle {cyc}")
        ax2.axhline(0, color="black", lw=0.8, ls="--")
        ax2.set_xlabel("Row index within cycle")
        ax2.set_ylabel("Capacity (Ah)")
        ax2.set_title(f"#{bid} {label}\nCapacity (resets each cycle?)",
                      fontsize=9, fontweight="bold")
        ax2.legend(fontsize=7, loc="best")

    fig.suptitle(
        "DIAG 1: Raw Current, Voltage, and Capacity Profiles\n"
        "Key questions: (1) Is positive current = charge or discharge?\n"
        "(2) Does Capacity reset to 0 each cycle or accumulate?",
        fontsize=10, y=0.99
    )
    path = os.path.join(FIG_DIR, "DIAG1_Raw_Profiles")
    for ext in ["pdf", "png"]:
        fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Saved: DIAG1_Raw_Profiles.pdf / .png")


# =============================================================================
# DIAG 2: WHAT ACTUALLY PREDICTS DEGRADATION?
# =============================================================================

def diag2_degradation_drivers():
    """
    Load all batteries, extract features, and compute correlations
    between degradation rate and every available feature.
    Produces a correlation heatmap and scatter matrix.
    """
    print("\n" + "="*60)
    print("DIAG 2: What Actually Predicts Degradation?")
    print("="*60)

    records = []

    all_batteries = {
        **{bid: ("arb",   ARB_FOLDER)   for bid in
           [1,3,4,5,7,8,9,11,12,14,15,17,18,20,21,24,25,
            27,28,30,31,33,34,36,37,39,40,42,43,46,47,50,
            51,54,55,56,59,60,61,62,63,64,65,66,67,68,69,
            70,71,72,73,74,75,76,77]},
        **{bid: ("fixed", FIXED_FOLDER) for bid in
           [2,6,10,13,16,19,22,23,26,29,32,35,38,41,44,
            45,48,49,52,53,57,58]},
    }

    discharge_rate_map = {
        2: 3, 6: 3, 10: 3,
        13: 1, 16: 1, 23: 1,
        22: 2, 26: 2, 29: 2,
        19: 3, 41: 3, 58: 3,
        32: 2, 35: 2, 38: 2,
        45: 1, 49: 1, 53: 1,
        44: 2, 48: 2, 52: 2, 57: 2,
    }

    print(f"\n  Extracting features from all batteries...")
    for bid, (ftype, folder) in sorted(all_batteries.items()):
        data = load_all_xlsx(DATASET_ROOT, folder, bid)
        if data is None:
            continue

        cur  = data["Current(A)"].dropna()
        cap  = data["Capacity(Ah)"].dropna()
        n_cycles = data["Cycle_Index"].nunique()

        if n_cycles < 20:
            continue

        # ── Current statistics ────────────────────────────────────────────
        # Try both sign conventions
        pos_cur  = cur[cur >  0.05]
        neg_cur  = cur[cur < -0.05].abs()

        mean_pos = pos_cur.mean() if len(pos_cur) > 10 else np.nan
        mean_neg = neg_cur.mean() if len(neg_cur) > 10 else np.nan
        std_pos  = pos_cur.std()  if len(pos_cur) > 10 else np.nan

        # ── Q0: mean max capacity in first 5 cycles ───────────────────────
        early_cycles = sorted(data["Cycle_Index"].unique())[:5]
        q0_vals = []
        for cyc in early_cycles:
            cyc_cap = data[data["Cycle_Index"] == cyc]["Capacity(Ah)"].abs()
            if len(cyc_cap) > 2:
                q0_vals.append(cyc_cap.max())
        Q0 = np.mean(q0_vals) if q0_vals else np.nan

        # ── Degradation rate ──────────────────────────────────────────────
        D_vals = []
        for cyc in sorted(data["Cycle_Index"].unique()):
            cyc_cap = data[data["Cycle_Index"] == cyc]["Capacity(Ah)"].abs()
            if len(cyc_cap) > 2:
                D_vals.append(cyc_cap.max())

        if len(D_vals) < 20 or Q0 is None or Q0 < 0.3:
            continue

        cycle_nums = np.arange(len(D_vals))
        CR_series  = np.array(D_vals) / Q0 * 100
        slope, intercept, r, p, se = stats.linregress(cycle_nums, CR_series)
        D = -slope

        # ── Final temperature (if available) ─────────────────────────────
        mean_temp = np.nan
        if "Temperature(℃)" in data.columns:
            mean_temp = pd.to_numeric(data["Temperature(℃)"],
                                      errors="coerce").mean()

        # Nominal discharge C-rate from metadata
        disc_C = discharge_rate_map.get(bid, 3)  # arbitrary all = 3C

        records.append({
            "battery_id":       bid,
            "folder_type":      ftype,
            "Q0_Ah":            Q0,
            "mean_charge_A":    mean_pos,
            "mean_discharge_A": mean_neg,
            "std_charge_A":     std_pos,
            "variability_idx":  std_pos / mean_pos if mean_pos > 0 else np.nan,
            "n_cycles":         n_cycles,
            "discharge_C_nom":  disc_C,
            "mean_temp_C":      mean_temp,
            "degradation_rate": D,
            "lin_p":            p,
        })

    df = pd.DataFrame(records)
    df = df.dropna(subset=["degradation_rate", "Q0_Ah", "mean_charge_A"])
    print(f"\n  Batteries with full features: {len(df)}")
    print(f"\n  Feature summary:")
    print(df[["Q0_Ah","mean_charge_A","mean_discharge_A",
              "n_cycles","discharge_C_nom","degradation_rate"]].describe().round(3))

    # ── Pearson correlations with degradation ─────────────────────────────
    features = ["Q0_Ah", "mean_charge_A", "mean_discharge_A",
                "std_charge_A", "variability_idx",
                "n_cycles", "discharge_C_nom"]
    features = [f for f in features if f in df.columns]

    print("\n  Pearson correlations with degradation_rate:")
    print(f"  {'Feature':<25} {'r':>8} {'p-value':>10} {'|r|':>8}")
    print("  " + "-"*55)
    corr_results = []
    for feat in features:
        sub = df[[feat, "degradation_rate"]].dropna()
        if len(sub) < 5:
            continue
        r, p = stats.pearsonr(sub[feat], sub["degradation_rate"])
        corr_results.append((feat, r, p))
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"  {feat:<25} {r:>8.4f} {p:>10.4f} {abs(r):>8.4f} {sig}")

    corr_results.sort(key=lambda x: abs(x[1]), reverse=True)
    best_predictor = corr_results[0][0] if corr_results else None
    print(f"\n  Strongest predictor: {best_predictor}")

    # ── Figure: correlation matrix + scatter plots ────────────────────────
    fig = plt.figure(figsize=(18, 14))
    gs  = gridspec.GridSpec(3, 4, figure=fig,
                            hspace=0.50, wspace=0.40,
                            left=0.07, right=0.97,
                            top=0.92, bottom=0.07)

    plot_features = [f for f in
                     ["Q0_Ah", "mean_charge_A", "mean_discharge_A",
                      "n_cycles", "discharge_C_nom", "variability_idx",
                      "std_charge_A"]
                     if f in df.columns]

    for idx, feat in enumerate(plot_features[:12]):
        row = idx // 4
        col = idx  % 4
        ax  = fig.add_subplot(gs[row, col])

        arb   = df[df["folder_type"]=="arb"]
        fixed = df[df["folder_type"]=="fixed"]

        sub = df[[feat,"degradation_rate"]].dropna()
        if len(sub) < 4:
            ax.set_visible(False)
            continue

        ax.scatter(arb[feat], arb["degradation_rate"],
                   c="#3A7DC9", s=40, alpha=0.7, zorder=5,
                   edgecolors="white", lw=0.4, label="Arbitrary")
        ax.scatter(fixed[feat], fixed["degradation_rate"],
                   c="#E07B39", s=60, marker="^", alpha=0.85, zorder=5,
                   edgecolors="white", lw=0.4, label="Fixed")

        # OLS trendline
        x_s  = sub[feat].values
        y_s  = sub["degradation_rate"].values
        sl, ic, rv, pv, _ = stats.linregress(x_s, y_s)
        x_ln = np.linspace(x_s.min(), x_s.max(), 100)
        ax.plot(x_ln, ic + sl*x_ln, color="#333333",
                lw=1.5, ls="--", alpha=0.8)

        sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else "ns"
        ax.set_title(f"{feat}\nr={rv:.3f}, p={pv:.3f} {sig}",
                     fontsize=8.5, fontweight="bold")
        ax.set_xlabel(feat, fontsize=8)
        ax.set_ylabel("D (%/cycle)" if col==0 else "", fontsize=8)
        ax.tick_params(labelsize=7.5)
        if idx == 0:
            ax.legend(fontsize=7, loc="best")

    fig.suptitle(
        "DIAG 2: Feature Correlations with Degradation Rate\n"
        "Identifies what actually drives degradation in this dataset",
        fontsize=11, y=0.99
    )
    path = os.path.join(FIG_DIR, "DIAG2_Degradation_Drivers")
    for ext in ["pdf", "png"]:
        fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Saved: DIAG2_Degradation_Drivers.pdf / .png")

    return df, corr_results


# =============================================================================
# DIAG 3: Q0 DEEP DIVE — IS INITIAL CAPACITY THE HIDDEN DRIVER?
# =============================================================================

def diag3_q0_analysis(df):
    """
    Deep dive into Q0 as a potential degradation driver.
    If Q0 strongly predicts D, it suggests cell-to-cell manufacturing
    variability is the dominant source of degradation variance —
    a finding that has major implications for battery management.
    """
    print("\n" + "="*60)
    print("DIAG 3: Q0 Deep Dive")
    print("="*60)

    sub = df[["Q0_Ah","degradation_rate","folder_type",
              "mean_charge_A","discharge_C_nom"]].dropna()

    r_q0, p_q0 = stats.pearsonr(sub["Q0_Ah"], sub["degradation_rate"])
    r_ic, p_ic  = stats.pearsonr(sub["mean_charge_A"], sub["degradation_rate"])

    print(f"\n  Q0 vs Degradation:          r={r_q0:.4f}, p={p_q0:.6f}")
    print(f"  Mean charge rate vs Degrad: r={r_ic:.4f}, p={p_ic:.6f}")

    # Partial correlation: Q0 effect after removing Ic effect
    from scipy.stats import pearsonr
    # Residualise both Q0 and D against Ic
    sl_q, ic_q, *_ = stats.linregress(sub["mean_charge_A"], sub["Q0_Ah"])
    sl_d, ic_d, *_ = stats.linregress(sub["mean_charge_A"],
                                       sub["degradation_rate"])
    resid_q0 = sub["Q0_Ah"] - (ic_q + sl_q * sub["mean_charge_A"])
    resid_d  = sub["degradation_rate"] - (ic_d + sl_d * sub["mean_charge_A"])
    r_partial, p_partial = pearsonr(resid_q0, resid_d)
    print(f"  Partial corr (Q0→D | Ic):   r={r_partial:.4f}, p={p_partial:.6f}")

    # Multiple regression: D ~ Q0 + Ic
    X = np.column_stack([
        np.ones(len(sub)),
        sub["Q0_Ah"].values,
        sub["mean_charge_A"].values,
    ])
    y = sub["degradation_rate"].values
    # OLS via normal equations
    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        y_hat = X @ beta
        ss_res = np.sum((y - y_hat)**2)
        ss_tot = np.sum((y - y.mean())**2)
        r2_multi = 1 - ss_res/ss_tot
        print(f"\n  Multiple regression D ~ Q0 + Ic:")
        print(f"    intercept = {beta[0]:.4f}")
        print(f"    Q0 coeff  = {beta[1]:.4f}  (negative → higher Q0 = less degradation?)")
        print(f"    Ic coeff  = {beta[2]:.4f}")
        print(f"    R²        = {r2_multi:.4f}")
    except Exception as e:
        print(f"  Regression failed: {e}")
        r2_multi = np.nan
        beta = [np.nan, np.nan, np.nan]

    # ── Figure ────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.patch.set_facecolor("white")

    arb   = sub[sub["folder_type"]=="arb"]
    fixed = sub[sub["folder_type"]=="fixed"]

    # Panel (a): Q0 vs Degradation
    ax = axes[0, 0]
    ax.scatter(arb["Q0_Ah"],   arb["degradation_rate"],
               c="#3A7DC9", s=50, alpha=0.75, zorder=5,
               edgecolors="white", lw=0.5, label="Arbitrary")
    ax.scatter(fixed["Q0_Ah"], fixed["degradation_rate"],
               c="#E07B39", s=70, marker="^", alpha=0.85, zorder=5,
               edgecolors="white", lw=0.5, label="Fixed")
    x_l = np.linspace(sub["Q0_Ah"].min(), sub["Q0_Ah"].max(), 100)
    sl, ic, *_ = stats.linregress(sub["Q0_Ah"], sub["degradation_rate"])
    ax.plot(x_l, ic + sl*x_l, color="#D62728", lw=2, ls="--")
    ax.set_xlabel("Initial Capacity $Q_0$ (Ah)", fontsize=11)
    ax.set_ylabel("Degradation Rate $D$ (%/cycle)", fontsize=11)
    ax.set_title(f"(a) Q₀ vs Degradation\nr = {r_q0:.4f}, p = {p_q0:.4f}",
                 fontweight="bold", loc="left")
    ax.legend(fontsize=9)
    ax.text(0.97, 0.05,
            f"r = {r_q0:.3f}\np = {p_q0:.4f}",
            transform=ax.transAxes, fontsize=9, ha="right",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fff0f0",
                      ec="#D62728", lw=0.8))

    # Panel (b): Mean charge rate vs Degradation
    ax2 = axes[0, 1]
    ax2.scatter(arb["mean_charge_A"],   arb["degradation_rate"],
                c="#3A7DC9", s=50, alpha=0.75, zorder=5,
                edgecolors="white", lw=0.5, label="Arbitrary")
    ax2.scatter(fixed["mean_charge_A"], fixed["degradation_rate"],
                c="#E07B39", s=70, marker="^", alpha=0.85, zorder=5,
                edgecolors="white", lw=0.5, label="Fixed")
    x_l2 = np.linspace(sub["mean_charge_A"].min(),
                        sub["mean_charge_A"].max(), 100)
    sl2, ic2, *_ = stats.linregress(sub["mean_charge_A"],
                                     sub["degradation_rate"])
    ax2.plot(x_l2, ic2 + sl2*x_l2, color="#888888", lw=2, ls="--")
    ax2.set_xlabel("Mean Charge Rate $\\bar{I}_c$ (A)", fontsize=11)
    ax2.set_ylabel("Degradation Rate $D$ (%/cycle)", fontsize=11)
    ax2.set_title(f"(b) Mean Charge Rate vs Degradation\n"
                  f"r = {r_ic:.4f}, p = {p_ic:.4f}",
                  fontweight="bold", loc="left")
    ax2.legend(fontsize=9)

    # Panel (c): Q0 distribution — does it explain why D varies?
    ax3 = axes[1, 0]
    ax3.scatter(sub["Q0_Ah"], sub["mean_charge_A"],
                c=sub["degradation_rate"],
                cmap="RdYlGn_r", s=70, alpha=0.85, zorder=5,
                edgecolors="white", lw=0.5)
    sm = plt.cm.ScalarMappable(
        cmap="RdYlGn_r",
        norm=plt.Normalize(sub["degradation_rate"].min(),
                           sub["degradation_rate"].max())
    )
    plt.colorbar(sm, ax=ax3, label="Degradation Rate (%/cycle)", shrink=0.85)
    ax3.set_xlabel("Initial Capacity $Q_0$ (Ah)", fontsize=11)
    ax3.set_ylabel("Mean Charge Rate (A)", fontsize=11)
    ax3.set_title("(c) Q₀ vs Charge Rate\n(colour = degradation rate)",
                  fontweight="bold", loc="left")

    # Panel (d): Multiple regression residuals
    ax4 = axes[1, 1]
    if not np.isnan(r2_multi):
        y_hat2 = X @ beta
        residuals = y - y_hat2
        ax4.scatter(y_hat2, residuals,
                    c=["#3A7DC9" if t=="arb" else "#E07B39"
                       for t in sub["folder_type"]],
                    s=55, alpha=0.75, zorder=5,
                    edgecolors="white", lw=0.5)
        ax4.axhline(0, color="#D62728", lw=1.5, ls="--")
        ax4.set_xlabel("Fitted values D̂ (%/cycle)", fontsize=11)
        ax4.set_ylabel("Residuals (D − D̂) (%/cycle)", fontsize=11)
        ax4.set_title(f"(d) Multiple Regression Residuals\n"
                      f"D ~ Q₀ + $\\bar{{I}}_c$   $R^2$ = {r2_multi:.4f}",
                      fontweight="bold", loc="left")
        ax4.text(0.05, 0.95,
                 f"$\\beta_{{Q0}}$ = {beta[1]:.4f}\n"
                 f"$\\beta_{{Ic}}$ = {beta[2]:.4f}\n"
                 f"$R^2$ = {r2_multi:.4f}",
                 transform=ax4.transAxes, fontsize=9, va="top",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#f0f8f0",
                           ec="#2CA02C", lw=0.8))

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, ls="--", alpha=0.35, lw=0.6)

    fig.suptitle(
        "DIAG 3: Is Initial Capacity Q₀ the Hidden Degradation Driver?\n"
        "If Q₀ strongly predicts D, manufacturing variability dominates "
        "— not charging strategy",
        fontsize=11, y=0.99
    )
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "DIAG3_Q0_Analysis")
    for ext in ["pdf", "png"]:
        fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Saved: DIAG3_Q0_Analysis.pdf / .png")

    return r2_multi, beta


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("="*60)
    print("Battery Data Diagnostic")
    print("="*60)
    print(f"\nDataset root : {DATASET_ROOT}")
    print(f"Figures dir  : {os.path.abspath(FIG_DIR)}")

    # DIAG 1: Raw current profiles
    diag1_raw_profiles()

    # DIAG 2: Multivariate correlations
    df, corr_results = diag2_degradation_drivers()

    # DIAG 3: Q0 deep dive
    if df is not None and len(df) > 5:
        r2, beta = diag3_q0_analysis(df)

    print("\n" + "="*60)
    print("DIAGNOSTIC COMPLETE")
    print("="*60)
    print(f"\nFigures saved to: {os.path.abspath(FIG_DIR)}/")
    print("\nKey questions answered by each figure:")
    print("  DIAG1: Is Current(A) sign convention correct?")
    print("         Does Capacity(Ah) reset each cycle?")
    print("  DIAG2: Which feature best predicts degradation?")
    print("  DIAG3: Does Q0 (manufacturing variability) dominate?")
    print("\nBring these figures back and we decide the paper's direction.")
    print("="*60)


if __name__ == "__main__":
    main()
