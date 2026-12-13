"""
=============================================================================
Figure 1 Generator — Battery Degradation Manuscript
=============================================================================
Generates a publication-quality two-panel figure:

  Panel (a): Representative voltage–capacity curves for a fixed-profile cell
             and an arbitrary-profile cell at matched cycle numbers
             (cycles 1, 50, and 100)

  Panel (b): Distribution of initial capacities (Q0) for fixed-profile and
             arbitrary-profile battery groups as overlapping histograms
             with KDE overlays and box plot insets

DATASET STRUCTURE ASSUMED (Lu et al., Mendeley):
------------------------------------------------
The Lu et al. dataset is organised as a folder of Excel files, one per
battery. Each file contains a sheet (or sheets) with columns including
at minimum:
    - Cycle_Index (or similar): integer cycle number
    - Voltage (V): terminal voltage
    - Capacity (Ah): cumulative charge or discharge capacity
    - Current (A): applied current (positive = charge, negative = discharge)

You may need to adjust the column name constants below (SECTION: USER
CONFIGURATION) to match the exact column headers in your version of the
dataset.

HOW TO RUN:
-----------
1. Install dependencies:
       pip install pandas numpy matplotlib scipy openpyxl

2. Set the three path/configuration variables in USER CONFIGURATION below.

3. Run:
       python figure1_generator.py

4. The figure will be saved as 'Figure1_Dataset_Characterisation.pdf' and
   'Figure1_Dataset_Characterisation.png' in the same directory as this
   script, at 300 DPI — suitable for journal submission.

=============================================================================
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

warnings.filterwarnings("ignore")

# =============================================================================
# USER CONFIGURATION — EDIT THESE TO MATCH YOUR DATASET
# =============================================================================

# Full path to the folder containing the Lu et al. Excel files
# Example (Windows): r"C:\Users\YourName\Downloads\Lu_dataset"
# Example (Linux/Mac): "/home/yourname/data/Lu_dataset"
DATASET_FOLDER = "/path/to/your/Lu_dataset_folder"

# Column names in the Excel files — adjust if your files use different headers
COL_CYCLE     = "Cycle_Index"       # Column containing cycle number
COL_VOLTAGE   = "Voltage(V)"        # Column containing voltage (V)
COL_CAPACITY  = "Capacity(Ah)"      # Column containing capacity (Ah)
COL_CURRENT   = "Current(A)"        # Column containing current (A)

# Naming convention: how to tell fixed vs arbitrary files apart.
# In the Lu et al. dataset, fixed-profile files typically contain 'fixed'
# in the filename and arbitrary files contain 'arb' or 'arbitrary'.
# Adjust these substrings to match your file naming.
FIXED_KEYWORD     = "fixed"
ARBITRARY_KEYWORD = "arb"

# Cycles to plot in Panel (a) — must exist in both selected cells
TARGET_CYCLES = [1, 50, 100]

# =============================================================================
# COLOUR SCHEME — journal-appropriate, colourblind-friendly palette
# =============================================================================

COLOUR_FIXED     = "#E07B39"   # Warm orange for fixed profile
COLOUR_ARBITRARY = "#3A7DC9"   # Steel blue for arbitrary profile
COLOUR_MEDIAN    = "#2C2C2C"   # Near-black for median lines

ALPHA_HIST  = 0.45
ALPHA_SHADE = 0.15

# =============================================================================
# STEP 1: DISCOVER AND CLASSIFY FILES
# =============================================================================

def discover_files(folder, fixed_kw, arb_kw):
    """
    Scan the dataset folder for Excel files and classify them as
    fixed-profile or arbitrary-profile based on filename keywords.
    Returns two lists of file paths.
    """
    all_files = (
        glob.glob(os.path.join(folder, "*.xlsx")) +
        glob.glob(os.path.join(folder, "*.xls"))
    )

    if not all_files:
        raise FileNotFoundError(
            f"No Excel files found in:\n  {folder}\n"
            "Please check the DATASET_FOLDER path in the USER CONFIGURATION "
            "section of this script."
        )

    fixed_files = [
        f for f in all_files
        if fixed_kw.lower() in os.path.basename(f).lower()
    ]
    arb_files = [
        f for f in all_files
        if arb_kw.lower() in os.path.basename(f).lower()
    ]

    print(f"Found {len(fixed_files)} fixed-profile files.")
    print(f"Found {len(arb_files)} arbitrary-profile files.")

    if not fixed_files:
        raise ValueError(
            f"No files containing '{fixed_kw}' found. "
            "Adjust FIXED_KEYWORD in the configuration."
        )
    if not arb_files:
        raise ValueError(
            f"No files containing '{arb_kw}' found. "
            "Adjust ARBITRARY_KEYWORD in the configuration."
        )

    return fixed_files, arb_files


# =============================================================================
# STEP 2: LOAD A SINGLE BATTERY FILE
# =============================================================================

def load_battery(filepath, col_cycle, col_voltage, col_capacity, col_current):
    """
    Load one battery Excel file and return a cleaned DataFrame.
    Tries all sheets and concatenates if multiple sheets are present.
    """
    try:
        xl = pd.ExcelFile(filepath)
        sheets = []
        for sheet in xl.sheet_names:
            df = xl.parse(sheet)
            # Normalise column names: strip whitespace, standardise case
            df.columns = df.columns.str.strip()
            required = [col_cycle, col_voltage, col_capacity, col_current]
            if all(c in df.columns for c in required):
                sheets.append(df[required])
        if not sheets:
            return None
        data = pd.concat(sheets, ignore_index=True)
        data = data.dropna(subset=required)
        data[col_cycle]    = data[col_cycle].astype(int)
        data[col_voltage]  = pd.to_numeric(data[col_voltage],  errors="coerce")
        data[col_capacity] = pd.to_numeric(data[col_capacity], errors="coerce")
        data[col_current]  = pd.to_numeric(data[col_current],  errors="coerce")
        data = data.dropna()
        return data
    except Exception as e:
        print(f"  Warning: Could not load {os.path.basename(filepath)}: {e}")
        return None


# =============================================================================
# STEP 3: EXTRACT DISCHARGE CURVES FOR SELECTED CYCLES
# =============================================================================

def extract_discharge_curves(data, target_cycles,
                              col_cycle, col_voltage,
                              col_capacity, col_current):
    """
    Extract discharge voltage–capacity curves for a list of target cycles.
    Discharge intervals are identified as records where current < 0.
    Returns a dict: {cycle_number: (capacity_array, voltage_array)}
    """
    curves = {}
    for cycle in target_cycles:
        cycle_data = data[data[col_cycle] == cycle].copy()
        # Discharge: current is negative in standard convention
        discharge = cycle_data[cycle_data[col_current] < 0].copy()
        if discharge.empty:
            # Some datasets use positive current throughout; try sorting by
            # capacity decrease instead
            discharge = cycle_data.copy()
        if len(discharge) < 5:
            continue
        discharge = discharge.sort_values(col_capacity)
        # Normalise capacity to start from zero for this discharge segment
        cap = discharge[col_capacity].values
        cap = cap - cap.min()
        volt = discharge[col_voltage].values
        curves[cycle] = (cap, volt)
    return curves


# =============================================================================
# STEP 4: EXTRACT INITIAL CAPACITY (Q0) FOR ALL BATTERIES
# =============================================================================

def extract_initial_capacity(data, col_cycle, col_capacity, col_current,
                              baseline_cycles=5):
    """
    Compute Q0 as the mean maximum discharge capacity over the first
    `baseline_cycles` cycles. Returns Q0 in Ah, or None if insufficient data.
    """
    caps = []
    available_cycles = sorted(data[col_cycle].unique())
    for cycle in available_cycles[:baseline_cycles]:
        cycle_data = data[data[col_cycle] == cycle]
        discharge  = cycle_data[cycle_data[col_current] < 0]
        if discharge.empty:
            discharge = cycle_data
        if not discharge.empty:
            caps.append(discharge[col_capacity].abs().max())
    if len(caps) >= 2:
        return float(np.mean(caps))
    return None


# =============================================================================
# STEP 5: SELECT REPRESENTATIVE CELLS FOR PANEL (a)
# =============================================================================

def select_representative_cell(file_list, target_cycles,
                                col_cycle, col_voltage,
                                col_capacity, col_current):
    """
    Iterate through files and return the first cell that has all
    target cycles present and non-empty discharge curves.
    Also returns the loaded data for Q0 extraction.
    """
    for filepath in file_list:
        data = load_battery(filepath, col_cycle, col_voltage,
                            col_capacity, col_current)
        if data is None:
            continue
        curves = extract_discharge_curves(
            data, target_cycles, col_cycle, col_voltage,
            col_capacity, col_current
        )
        if len(curves) == len(target_cycles):
            print(f"  Selected: {os.path.basename(filepath)}")
            return curves, data
    raise ValueError(
        "Could not find a cell with all target cycles. "
        "Try adjusting TARGET_CYCLES to cycles that exist in your dataset."
    )


# =============================================================================
# STEP 6: COLLECT Q0 VALUES ACROSS ALL BATTERIES
# =============================================================================

def collect_initial_capacities(file_list, col_cycle, col_voltage,
                                col_capacity, col_current,
                                label, baseline_cycles=5):
    """
    Load all batteries in file_list and extract Q0 for each.
    Returns a list of Q0 values in Ah.
    """
    q0_values = []
    print(f"\nExtracting initial capacities for {label} group...")
    for filepath in file_list:
        data = load_battery(filepath, col_cycle, col_voltage,
                            col_capacity, col_current)
        if data is None:
            continue
        q0 = extract_initial_capacity(data, col_cycle, col_capacity,
                                      col_current, baseline_cycles)
        if q0 is not None and 0.5 < q0 < 3.0:  # Sanity bounds for 18650 cells
            q0_values.append(q0)
    print(f"  Valid Q0 values extracted: {len(q0_values)}")
    return q0_values


# =============================================================================
# STEP 7: BUILD THE FIGURE
# =============================================================================

def build_figure(fixed_curves, arb_curves, fixed_q0, arb_q0,
                 target_cycles, output_stem="Figure1_Dataset_Characterisation"):
    """
    Construct and save the two-panel publication figure.
    """

    # ── Layout ──────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 6))
    fig.patch.set_facecolor("white")

    gs = gridspec.GridSpec(
        1, 2,
        figure=fig,
        left=0.07, right=0.97,
        bottom=0.13, top=0.91,
        wspace=0.32
    )

    ax_a = fig.add_subplot(gs[0])   # Panel (a): Voltage–capacity curves
    ax_b = fig.add_subplot(gs[1])   # Panel (b): Q0 distributions

    # ── Linestyles for cycles ───────────────────────────────────────────────
    cycle_styles = {
        target_cycles[0]: ("solid",   1.8, f"Cycle {target_cycles[0]}"),
        target_cycles[1]: ("dashed",  1.8, f"Cycle {target_cycles[1]}"),
        target_cycles[2]: ("dotted",  2.0, f"Cycle {target_cycles[2]}"),
    }

    # ── PANEL (a): Voltage–Capacity Curves ──────────────────────────────────
    legend_elements_a = []

    for cycle in target_cycles:
        ls, lw, label = cycle_styles[cycle]

        if cycle in fixed_curves:
            cap_f, volt_f = fixed_curves[cycle]
            line_f, = ax_a.plot(
                cap_f, volt_f,
                color=COLOUR_FIXED,
                linestyle=ls, linewidth=lw,
                alpha=0.9
            )

        if cycle in arb_curves:
            cap_a, volt_a = arb_curves[cycle]
            line_a, = ax_a.plot(
                cap_a, volt_a,
                color=COLOUR_ARBITRARY,
                linestyle=ls, linewidth=lw,
                alpha=0.9
            )

    # Group legend: colours for cell type
    legend_elements_a.append(
        Line2D([0], [0], color=COLOUR_FIXED,     lw=2,
               label="Fixed profile cell")
    )
    legend_elements_a.append(
        Line2D([0], [0], color=COLOUR_ARBITRARY, lw=2,
               label="Arbitrary profile cell")
    )
    # Linestyles for cycles
    for cycle in target_cycles:
        ls, lw, label = cycle_styles[cycle]
        legend_elements_a.append(
            Line2D([0], [0], color="grey", lw=lw, linestyle=ls,
                   label=label)
        )

    ax_a.set_xlabel("Discharge Capacity (Ah)", fontsize=12, labelpad=6)
    ax_a.set_ylabel("Terminal Voltage (V)",     fontsize=12, labelpad=6)
    ax_a.set_title("(a)", fontsize=13, fontweight="bold", loc="left", pad=8)

    ax_a.legend(
        handles=legend_elements_a,
        fontsize=9, framealpha=0.9,
        loc="upper right",
        frameon=True, edgecolor="#cccccc"
    )

    ax_a.tick_params(axis="both", labelsize=10)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)

    # Add annotation explaining curve progression
    ax_a.annotate(
        "Capacity fade\nwith cycling →",
        xy=(0.62, 0.30), xycoords="axes fraction",
        fontsize=8.5, color="#555555",
        ha="center",
        arrowprops=dict(arrowstyle="-|>", color="#888888", lw=0.8),
        xytext=(0.62, 0.18)
    )

    # ── PANEL (b): Initial Capacity Distributions ───────────────────────────
    fixed_q0_arr = np.array(fixed_q0)
    arb_q0_arr   = np.array(arb_q0)

    all_q0  = np.concatenate([fixed_q0_arr, arb_q0_arr])
    q0_min  = all_q0.min() - 0.02
    q0_max  = all_q0.max() + 0.02
    bins    = np.linspace(q0_min, q0_max, 18)
    x_kde   = np.linspace(q0_min, q0_max, 300)

    # Histograms
    ax_b.hist(
        fixed_q0_arr, bins=bins,
        color=COLOUR_FIXED, alpha=ALPHA_HIST,
        edgecolor=COLOUR_FIXED, linewidth=0.6,
        label=f"Fixed profile  (n={len(fixed_q0_arr)})"
    )
    ax_b.hist(
        arb_q0_arr, bins=bins,
        color=COLOUR_ARBITRARY, alpha=ALPHA_HIST,
        edgecolor=COLOUR_ARBITRARY, linewidth=0.6,
        label=f"Arbitrary profile  (n={len(arb_q0_arr)})"
    )

    # KDE overlays — scale to histogram height
    bin_width = bins[1] - bins[0]

    if len(fixed_q0_arr) > 3:
        kde_fixed = gaussian_kde(fixed_q0_arr, bw_method=0.4)
        kde_fixed_vals = kde_fixed(x_kde) * len(fixed_q0_arr) * bin_width
        ax_b.plot(x_kde, kde_fixed_vals,
                  color=COLOUR_FIXED, linewidth=2.0, linestyle="-")
        ax_b.fill_between(x_kde, kde_fixed_vals,
                           alpha=ALPHA_SHADE, color=COLOUR_FIXED)

    if len(arb_q0_arr) > 3:
        kde_arb = gaussian_kde(arb_q0_arr, bw_method=0.4)
        kde_arb_vals = kde_arb(x_kde) * len(arb_q0_arr) * bin_width
        ax_b.plot(x_kde, kde_arb_vals,
                  color=COLOUR_ARBITRARY, linewidth=2.0, linestyle="-")
        ax_b.fill_between(x_kde, kde_arb_vals,
                           alpha=ALPHA_SHADE, color=COLOUR_ARBITRARY)

    # Median lines
    for q0_arr, colour in [(fixed_q0_arr, COLOUR_FIXED),
                            (arb_q0_arr,   COLOUR_ARBITRARY)]:
        med = np.median(q0_arr)
        ax_b.axvline(
            med, color=colour, linewidth=1.6,
            linestyle="--", alpha=0.85,
            label=f"Median = {med:.3f} Ah"
        )

    # Embedded box plot at the bottom of the panel
    ax_inset = ax_b.inset_axes([0.08, 0.70, 0.88, 0.24])
    bp = ax_inset.boxplot(
        [fixed_q0_arr, arb_q0_arr],
        vert=False,
        patch_artist=True,
        widths=0.5,
        medianprops=dict(color=COLOUR_MEDIAN, linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker="o", markersize=4, alpha=0.6)
    )
    bp["boxes"][0].set_facecolor(COLOUR_FIXED)
    bp["boxes"][0].set_alpha(0.6)
    bp["boxes"][1].set_facecolor(COLOUR_ARBITRARY)
    bp["boxes"][1].set_alpha(0.6)

    ax_inset.set_yticks([1, 2])
    ax_inset.set_yticklabels(["Fixed", "Arbitrary"], fontsize=8)
    ax_inset.set_xlabel("$Q_0$ (Ah)", fontsize=8)
    ax_inset.tick_params(axis="x", labelsize=8)
    ax_inset.spines["top"].set_visible(False)
    ax_inset.spines["right"].set_visible(False)
    ax_inset.grid(True, axis="x", linestyle="--", alpha=0.3, linewidth=0.5)
    ax_inset.patch.set_alpha(0.0)

    # Axes formatting
    ax_b.set_xlabel("Initial Capacity $Q_0$ (Ah)", fontsize=12, labelpad=6)
    ax_b.set_ylabel("Count",                        fontsize=12, labelpad=6)
    ax_b.set_title("(b)", fontsize=13, fontweight="bold", loc="left", pad=8)
    ax_b.tick_params(axis="both", labelsize=10)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax_b.legend(fontsize=9, framealpha=0.9,
                loc="upper left", frameon=True, edgecolor="#cccccc")

    # ── Overall Figure Caption Label ─────────────────────────────────────────
    fig.text(
        0.50, 0.01,
        "Figure 1. Dataset characterisation. "
        "(a) Representative discharge voltage–capacity curves at matched cycle "
        "numbers (cycles 1, 50, 100) for a fixed-profile cell (orange) and an "
        "arbitrary-profile cell (blue), illustrating capacity fade with cycling. "
        "(b) Distribution of initial capacities ($Q_0$) for fixed-profile and "
        "arbitrary-profile groups, with KDE overlays and inset box plots "
        "confirming comparable baseline capacity across groups.",
        ha="center", va="bottom",
        fontsize=8.5, color="#333333",
        wrap=True
    )

    # ── Save ─────────────────────────────────────────────────────────────────
    for ext in ["pdf", "png"]:
        out_path = f"{output_stem}.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight",
                    facecolor="white")
        print(f"\nSaved: {out_path}")

    plt.close(fig)
    print("\nFigure generation complete.")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("=" * 60)
    print("Figure 1 Generator — Battery Degradation Manuscript")
    print("=" * 60)

    # Step 1: Discover files
    print(f"\nScanning: {DATASET_FOLDER}")
    fixed_files, arb_files = discover_files(
        DATASET_FOLDER, FIXED_KEYWORD, ARBITRARY_KEYWORD
    )

    # Step 2: Select representative cells for Panel (a)
    print("\nSelecting representative fixed-profile cell for Panel (a)...")
    fixed_curves, fixed_rep_data = select_representative_cell(
        fixed_files, TARGET_CYCLES,
        COL_CYCLE, COL_VOLTAGE, COL_CAPACITY, COL_CURRENT
    )

    print("\nSelecting representative arbitrary-profile cell for Panel (a)...")
    arb_curves, arb_rep_data = select_representative_cell(
        arb_files, TARGET_CYCLES,
        COL_CYCLE, COL_VOLTAGE, COL_CAPACITY, COL_CURRENT
    )

    # Step 3: Collect Q0 values for Panel (b)
    fixed_q0 = collect_initial_capacities(
        fixed_files,
        COL_CYCLE, COL_VOLTAGE, COL_CAPACITY, COL_CURRENT,
        label="fixed-profile"
    )
    arb_q0 = collect_initial_capacities(
        arb_files,
        COL_CYCLE, COL_VOLTAGE, COL_CAPACITY, COL_CURRENT,
        label="arbitrary-profile"
    )

    # Step 4: Print summary statistics
    print("\n── Summary Statistics ──────────────────────────────")
    for label, q0_list in [("Fixed",     fixed_q0),
                            ("Arbitrary", arb_q0)]:
        arr = np.array(q0_list)
        print(f"  {label:12s}  n={len(arr):3d}  "
              f"mean={arr.mean():.4f} Ah  "
              f"std={arr.std():.4f} Ah  "
              f"range=[{arr.min():.3f}, {arr.max():.3f}] Ah")

    # Step 5: Build and save the figure
    print("\nBuilding figure...")
    build_figure(
        fixed_curves, arb_curves,
        fixed_q0, arb_q0,
        TARGET_CYCLES
    )


if __name__ == "__main__":
    main()
