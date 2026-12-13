"""
revision_diagnostics_G.py
Raw-data diagnostics (section G) for NEXRES-D-26-00964, standalone and fast.

Each Excel workbook is read ONCE and cached to ./revision_outputs/raw_cache.pkl,
so a second run takes seconds. Progress is printed for every cell.

  G1  Cycle_Index range of each workbook, and overlap between the
      first-20-cycle file and the remaining-cycles file
  G2  per-cycle charge current for example cells (figure R2 + CSV)
  G3  sigma(Ic), mu(Ic) and D recomputed from the remaining-cycles file only
  G4  discharge capacity definitions and implied nominal (1C) capacity

Run (same folder as battery_analysis_pipeline_v2.py):
    python revision_diagnostics_G.py
"""

import os
import sys
import time
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore")

DATASET_ROOT = r"C:\BatteryStrorage\BatteryDataSet"   # <- SET YOUR PATH HERE
OUT_DIR = "./revision_outputs"
CACHE = os.path.join(OUT_DIR, "raw_cache.pkl")
EXAMPLE_CELLS = {44: "fixed 1C", 32: "fixed 2C", 6: "fixed 3C", 1: "arbitrary"}
os.makedirs(OUT_DIR, exist_ok=True)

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


def charge_group(bid):
    meta = v2.BATTERY_META[bid]
    return "arbitrary" if meta[3] == "arb" else "fixed_" + meta[0]


# -----------------------------------------------------------------------------
# Load every workbook once (with cache)
# -----------------------------------------------------------------------------

def load_all_raw():
    if os.path.exists(CACHE):
        print(f"  Using cache {CACHE} (delete it to re-read the Excel files)")
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    raw = {}
    ids = sorted(v2.BATTERY_META)
    t0 = time.time()
    for k, bid in enumerate(ids, 1):
        ftype = v2.BATTERY_META[bid][3]
        f20, cyc = v2.find_battery_files(DATASET_ROOT, ftype, bid)
        raw[bid] = {"first20": v2.load_excel_file(f20) if f20 else None,
                    "cycles": v2.load_excel_file(cyc) if cyc else None,
                    "f20_name": os.path.basename(f20) if f20 else None,
                    "cyc_name": os.path.basename(cyc) if cyc else None}
        print(f"  [{k:2d}/{len(ids)}] #{bid:<3d} loaded "
              f"({time.time() - t0:6.0f} s elapsed)")
    with open(CACHE, "wb") as f:
        pickle.dump(raw, f)
    return raw


def merged(raw, bid):
    """Exactly what v2.load_battery_data does: concat then sort by cycle."""
    parts = [p for p in (raw[bid]["first20"], raw[bid]["cycles"]) if p is not None]
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True).sort_values(
        "Cycle_Index").reset_index(drop=True)


# -----------------------------------------------------------------------------
# G1
# -----------------------------------------------------------------------------

def g1(raw):
    header("G1. CYCLE_INDEX RANGES PER WORKBOOK (do the two files overlap?)")
    rows = []
    for bid, r in raw.items():
        info = {"battery_id": bid, "group": charge_group(bid)}
        sets = {}
        for tag in ("first20", "cycles"):
            d = r[tag]
            if d is None:
                continue
            ci = d["Cycle_Index"]
            info[f"{tag}_min"] = int(ci.min())
            info[f"{tag}_max"] = int(ci.max())
            info[f"{tag}_n_cycles"] = int(ci.nunique())
            info[f"{tag}_rows"] = len(d)
            sets[tag] = set(ci.unique())
        info["overlap_cycles"] = (len(sets["first20"] & sets["cycles"])
                                  if len(sets) == 2 else np.nan)
        rows.append(info)
    fr = pd.DataFrame(rows)
    fr.to_csv(os.path.join(OUT_DIR, "file_cycle_ranges.csv"), index=False)
    print(fr.to_string(index=False))
    n_ov = int((fr.overlap_cycles > 0).sum())
    print(f"\n  Cells whose two workbooks share Cycle_Index values: "
          f"{n_ov} of {len(fr)}")
    if n_ov:
        print("  WARNING: v2 groups rows by Cycle_Index after concatenating,")
        print("  so shared indices merge two different cycles into one.")
    return fr


# -----------------------------------------------------------------------------
# G2
# -----------------------------------------------------------------------------

def g2(raw):
    header("G2. PER-CYCLE CHARGE CURRENT FOR EXAMPLE CELLS")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    out = []
    for ax, (bid, lbl) in zip(axes.ravel(), EXAMPLE_CELLS.items()):
        data = merged(raw, bid)
        if data is None:
            ax.set_title(f"#{bid} not found"); continue
        s = v2.compute_cycle_summary(data)
        ch = data[data["Current(A)"] > 0.05]
        s["n_charge_rows"] = s["cycle"].map(ch.groupby("Cycle_Index").size())
        s["battery_id"] = bid
        out.append(s)
        ax.plot(s.cycle, s.mean_charge_current, "o-", ms=3,
                label="per-cycle mean charge I")
        ax.plot(s.cycle, s.max_charge_current, "s", ms=2, alpha=0.6,
                label="per-cycle max charge I")
        ax.set_title(f"#{bid} ({lbl}): SD of per-cycle means = "
                     f"{s.mean_charge_current.std():.3f} A", fontsize=10)
        ax.set_xlabel("Cycle_Index"); ax.set_ylabel("Current (A)")
        ax.legend(fontsize=8)
        print(f"\n  #{bid} ({lbl}), first 25 cycles:")
        print(s[["cycle", "mean_charge_current", "max_charge_current",
                 "n_charge_rows", "discharge_capacity"]].head(25)
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"R2_per_cycle_current.{ext}"), dpi=300)
    plt.close(fig)
    if out:
        pd.concat(out).to_csv(os.path.join(OUT_DIR, "per_cycle_examples.csv"),
                              index=False)

    # One within-cycle current trace per example cell (cycle 30)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (bid, lbl) in zip(axes.ravel(), EXAMPLE_CELLS.items()):
        data = merged(raw, bid)
        if data is None:
            continue
        cyc = data[data.Cycle_Index == 30]
        ax.plot(np.arange(len(cyc)), cyc["Current(A)"].values, lw=1)
        ax.set_title(f"#{bid} ({lbl}): current trace, cycle 30", fontsize=10)
        ax.set_xlabel("data point within cycle"); ax.set_ylabel("Current (A)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"R2b_within_cycle_trace.{ext}"), dpi=300)
    plt.close(fig)


# -----------------------------------------------------------------------------
# G3
# -----------------------------------------------------------------------------

def g3(raw, feats):
    header("G3. FEATURES FROM THE REMAINING-CYCLES WORKBOOK ONLY")
    rows = []
    for bid, r in raw.items():
        d = r["cycles"]
        if d is None:
            continue
        s = v2.compute_cycle_summary(d).dropna(subset=["discharge_capacity"])
        if len(s) < 20:
            continue
        q0 = s.discharge_capacity.head(5).mean()
        cr = s.discharge_capacity.values / q0 * 100
        rows.append(dict(battery_id=bid, group=charge_group(bid),
                         mu_rem=s.mean_charge_current.mean(),
                         sigma_rem=s.mean_charge_current.std(),
                         D_rem=-stats.linregress(s.cycle.values, cr).slope,
                         n_rem=len(s)))
    g = pd.DataFrame(rows)
    if feats is not None:
        g = g.merge(feats[["battery_id", "mean_charge_A", "std_charge_A",
                           "degradation_rate"]], on="battery_id", how="left")
    g.to_csv(os.path.join(OUT_DIR, "G3_remaining_cycles_only.csv"), index=False)
    print(g.groupby("group").mean(numeric_only=True).round(3).to_string())
    if len(g) > 5:
        print()
        for col in ("mu_rem", "sigma_rem"):
            r, p = stats.pearsonr(g[col], g.D_rem)
            print(f"  {col:9s} vs D_rem: r = {r:.3f} (p = {p:.3g})")


# -----------------------------------------------------------------------------
# G4
# -----------------------------------------------------------------------------

def g4(raw):
    header("G4. DISCHARGE CAPACITY DEFINITIONS AND IMPLIED NOMINAL CAPACITY")
    rows = []
    for bid in raw:
        data = merged(raw, bid)
        if data is None:
            continue
        first = data[data.Cycle_Index.between(1, 5)]
        dis = first[first["Current(A)"] < -0.05]
        chg = first[first["Current(A)"] > 0.05]
        per = dis.groupby("Cycle_Index")["Capacity(Ah)"]
        rows.append(dict(battery_id=bid, group=charge_group(bid),
                         Q0_max=per.max().mean(),
                         Q0_max_minus_min=(per.max() - per.min()).mean(),
                         register_at_discharge_start=per.first().mean(),
                         max_charge_I=chg["Current(A)"].max(),
                         median_charge_I=chg["Current(A)"].median()))
    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(OUT_DIR, "G4_capacity_definitions.csv"), index=False)
    print(g.groupby("group").mean(numeric_only=True).round(3).to_string())
    print("\n  register_at_discharge_start near 0 -> the register resets at")
    print("  discharge onset, so Q0_max is the true discharge capacity.")
    print("  max_charge_I of the fixed 1C cells approximates the 1C current,")
    print("  i.e. the capacity (Ah) the test protocol used as nominal.")


def main():
    sys.stdout = Tee(os.path.join(OUT_DIR, "revision_G_log.txt"))
    header("SECTION G RAW-DATA DIAGNOSTICS  (NEXRES-D-26-00964)")
    raw = load_all_raw()
    fpath = os.path.join(OUT_DIR, "battery_features.csv")
    feats = pd.read_csv(fpath) if os.path.exists(fpath) else None
    g1(raw)
    g2(raw)
    g3(raw, feats)
    g4(raw)
    header("DONE")
    print(f"  Outputs in {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()
