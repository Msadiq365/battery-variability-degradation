"""
=============================================================================
Battery Dataset Path Finder and Validator
=============================================================================
Run this script FIRST to automatically find your dataset and generate
the exact DATASET_ROOT string to paste into battery_analysis_pipeline.py

Usage:
    python find_dataset.py

It will:
  1. Search your entire system for the Lu et al. dataset folder
  2. Validate the folder structure and file contents
  3. Print the exact path string to copy into the main script
  4. Diagnose any structural issues before you run the full pipeline
=============================================================================
"""

import os
import sys
import glob
import platform

# =============================================================================
# CONFIGURATION — Edit these only if your folder names are different
# =============================================================================

# These are the exact sub-folder names inside the dataset root.
# Check your actual folder names and adjust if needed.
POSSIBLE_ARB_NAMES = [
    "Cycled_with_Arbitrary_Uses_Profiles",
    "Cycled_with_Arbitrary_Use_Profiles",
    "Arbitrary",
    "ArbitraryProfiles",
    "arbitrary",
]

POSSIBLE_FIXED_NAMES = [
    "Cycled_with_Fixed_Current_Profiles",
    "Cycled_with_Fixed_Profiles",
    "Fixed",
    "FixedProfiles",
    "fixed",
]

# A filename fragment that appears in the dataset Excel files
DATASET_FILE_FRAGMENT = "LR1865SZ"

# =============================================================================
# STEP 1: PRINT SYSTEM INFORMATION
# =============================================================================

print("=" * 65)
print("Battery Dataset Path Finder")
print("=" * 65)
print(f"\nSystem   : {platform.system()} {platform.release()}")
print(f"Python   : {sys.version.split()[0]}")
print(f"CWD      : {os.getcwd()}")

# =============================================================================
# STEP 2: CHECK IF USER ALREADY HAS A PATH — ask them to paste it
# =============================================================================

print("\n" + "-" * 65)
print("OPTION A: If you know where your dataset is, paste the path below.")
print("          Press ENTER to skip and auto-search instead.")
print("-" * 65)

try:
    user_path = input("\nDataset path (or press ENTER to auto-search): ").strip()
    user_path = user_path.strip('"').strip("'")   # Remove any surrounding quotes
except EOFError:
    user_path = ""

# =============================================================================
# STEP 3: VALIDATE A GIVEN PATH OR AUTO-SEARCH
# =============================================================================

def check_folder_names(root):
    """
    Check which ARB and FIXED folder names exist inside root.
    Returns (arb_name, fixed_name) or (None, None).
    """
    if not os.path.isdir(root):
        return None, None

    contents = os.listdir(root)

    arb_found   = None
    fixed_found = None

    for name in POSSIBLE_ARB_NAMES:
        if name in contents and os.path.isdir(os.path.join(root, name)):
            arb_found = name
            break

    for name in POSSIBLE_FIXED_NAMES:
        if name in contents and os.path.isdir(os.path.join(root, name)):
            fixed_found = name
            break

    # If exact names not found, try case-insensitive partial match
    if arb_found is None:
        for item in contents:
            if "arb" in item.lower() and os.path.isdir(os.path.join(root, item)):
                arb_found = item
                break

    if fixed_found is None:
        for item in contents:
            if "fixed" in item.lower() and os.path.isdir(os.path.join(root, item)):
                fixed_found = item
                break

    return arb_found, fixed_found


def validate_dataset_root(root):
    """
    Full validation of a dataset root path.
    Returns a dict with validation results.
    """
    result = {
        "root":        root,
        "root_exists": os.path.isdir(root),
        "arb_name":    None,
        "fixed_name":  None,
        "arb_folders": [],
        "fixed_folders": [],
        "sample_arb_file":   None,
        "sample_fixed_file": None,
        "arb_columns":   None,
        "fixed_columns": None,
        "valid":         False,
        "issues":        [],
    }

    if not result["root_exists"]:
        result["issues"].append(f"Root folder does not exist: {root}")
        return result

    # Find sub-folder names
    arb_name, fixed_name = check_folder_names(root)
    result["arb_name"]   = arb_name
    result["fixed_name"] = fixed_name

    if arb_name is None:
        result["issues"].append(
            f"Could not find arbitrary profiles folder inside:\n  {root}\n"
            f"  Looked for: {POSSIBLE_ARB_NAMES}\n"
            f"  Contents: {os.listdir(root)[:10]}"
        )
    if fixed_name is None:
        result["issues"].append(
            f"Could not find fixed profiles folder inside:\n  {root}\n"
            f"  Looked for: {POSSIBLE_FIXED_NAMES}\n"
            f"  Contents: {os.listdir(root)[:10]}"
        )

    if arb_name is None or fixed_name is None:
        return result

    # Count battery sub-folders
    arb_root   = os.path.join(root, arb_name)
    fixed_root = os.path.join(root, fixed_name)

    arb_subdirs = sorted([
        d for d in os.listdir(arb_root)
        if os.path.isdir(os.path.join(arb_root, d))
    ])
    fixed_subdirs = sorted([
        d for d in os.listdir(fixed_root)
        if os.path.isdir(os.path.join(fixed_root, d))
    ])

    result["arb_folders"]   = arb_subdirs
    result["fixed_folders"] = fixed_subdirs

    if len(arb_subdirs) == 0:
        result["issues"].append(f"No battery sub-folders found in {arb_root}")
    if len(fixed_subdirs) == 0:
        result["issues"].append(f"No battery sub-folders found in {fixed_root}")

    # Find and read a sample Excel file
    for group_root, group_label, key in [
        (arb_root,   "Arbitrary", "arb"),
        (fixed_root, "Fixed",     "fixed"),
    ]:
        xlsx_files = (
            glob.glob(os.path.join(group_root, "*", "*.xlsx")) +
            glob.glob(os.path.join(group_root, "*", "*.xls"))
        )
        if not xlsx_files:
            result["issues"].append(
                f"No Excel files found in {group_root}. "
                f"Check that files end in .xlsx or .xls"
            )
            continue

        result[f"sample_{key}_file"] = xlsx_files[0]

        try:
            import pandas as pd
            df_sample = pd.read_excel(xlsx_files[0], nrows=5)
            df_sample.columns = df_sample.columns.str.strip()
            result[f"{key}_columns"] = list(df_sample.columns)

            # Check required columns
            required = ["Current(A)", "Capacity(Ah)", "Cycle_Index"]
            missing  = [c for c in required if c not in df_sample.columns]
            if missing:
                result["issues"].append(
                    f"{group_label} files missing columns: {missing}\n"
                    f"  Found columns: {list(df_sample.columns)}"
                )
        except Exception as e:
            result["issues"].append(
                f"Could not read {group_label} Excel file: {e}\n"
                f"  File: {xlsx_files[0]}\n"
                f"  Try: pip install openpyxl"
            )

    result["valid"] = len(result["issues"]) == 0
    return result


def auto_search(search_roots):
    """
    Search common locations for the dataset folder.
    Returns a list of candidate root paths found.
    """
    print("\nSearching for dataset... (this may take 30-60 seconds)")
    candidates = []

    for search_root in search_roots:
        if not os.path.isdir(search_root):
            continue
        print(f"  Scanning: {search_root}")
        try:
            for dirpath, dirnames, filenames in os.walk(search_root):
                # Skip hidden and system folders
                dirnames[:] = [
                    d for d in dirnames
                    if not d.startswith(".")
                    and d not in ["Windows", "Program Files",
                                  "ProgramData", "AppData",
                                  "System32", "SysWOW64",
                                  "__pycache__", ".git",
                                  "node_modules", "site-packages"]
                ]
                # Look for xlsx files containing the dataset filename fragment
                for fname in filenames:
                    if (DATASET_FILE_FRAGMENT.lower() in fname.lower()
                            and fname.endswith((".xlsx", ".xls"))):
                        # Walk up to find the dataset root
                        # (should be 3 levels up: root/group/battery/file)
                        battery_dir = dirpath
                        group_dir   = os.path.dirname(battery_dir)
                        root_dir    = os.path.dirname(group_dir)

                        if root_dir not in candidates:
                            arb_n, fixed_n = check_folder_names(root_dir)
                            if arb_n and fixed_n:
                                print(f"    ✓ Found candidate: {root_dir}")
                                candidates.append(root_dir)
                        break   # One file per folder is enough
        except PermissionError:
            pass

    return candidates


# =============================================================================
# STEP 4: RUN VALIDATION OR SEARCH
# =============================================================================

validated_root = None
arb_name_found = None
fixed_name_found = None

if user_path:
    # Validate the path the user provided
    print(f"\nValidating path: {user_path}")
    res = validate_dataset_root(user_path)

    if res["valid"]:
        print("  ✓ Path is valid!")
        validated_root   = user_path
        arb_name_found   = res["arb_name"]
        fixed_name_found = res["fixed_name"]
    else:
        print("  ✗ Issues found:")
        for issue in res["issues"]:
            print(f"    • {issue}")
        print("\n  Attempting auto-search to find the correct path...")

if validated_root is None:
    # Auto-search common locations
    system = platform.system()
    if system == "Windows":
        search_roots = [
            os.path.expanduser("~\\Downloads"),
            os.path.expanduser("~\\Desktop"),
            os.path.expanduser("~\\Documents"),
            "C:\\",
            "D:\\",
            "E:\\",
        ]
    elif system == "Darwin":  # Mac
        search_roots = [
            os.path.expanduser("~/Downloads"),
            os.path.expanduser("~/Desktop"),
            os.path.expanduser("~/Documents"),
            os.path.expanduser("~"),
        ]
    else:  # Linux
        search_roots = [
            os.path.expanduser("~/Downloads"),
            os.path.expanduser("~/Desktop"),
            os.path.expanduser("~/Documents"),
            os.path.expanduser("~"),
            "/mnt",
            "/media",
        ]

    candidates = auto_search(search_roots)

    if not candidates:
        print("\n  ✗ Auto-search did not find the dataset.")
        print("\n  Possible reasons:")
        print("  1. The dataset is on an external drive not in the search path")
        print("  2. The Excel files do not contain 'LR1865SZ' in the filename")
        print("     (check your actual filenames and update DATASET_FILE_FRAGMENT)")
        print("  3. The dataset folder structure is different from expected")
        print("\n  Manual fix — open your dataset folder in Explorer/Finder,")
        print("  copy the full path of the folder that CONTAINS both:")
        print("    'Cycled with Arbitrary Uses Profiles'")
        print("    'Cycled with Fixed Current Profiles'")
        print("  Then paste it into DATASET_ROOT in battery_analysis_pipeline.py")
        sys.exit(1)

    # Validate all candidates and pick the best
    for candidate in candidates:
        res = validate_dataset_root(candidate)
        if res["valid"]:
            validated_root   = candidate
            arb_name_found   = res["arb_name"]
            fixed_name_found = res["fixed_name"]
            break
        else:
            print(f"\n  Candidate {candidate} has issues: {res['issues']}")

# =============================================================================
# STEP 5: PRINT DETAILED VALIDATION REPORT
# =============================================================================

if validated_root is None:
    print("\n✗ Could not find a valid dataset root.")
    print("  Please manually locate your dataset and set DATASET_ROOT.")
    sys.exit(1)

res = validate_dataset_root(validated_root)

print("\n" + "=" * 65)
print("VALIDATION REPORT")
print("=" * 65)

print(f"\n  Dataset root    : {validated_root}")
print(f"  Arbitrary folder: {res['arb_name']}")
print(f"  Fixed folder    : {res['fixed_name']}")
print(f"  Arbitrary groups: {len(res['arb_folders'])} sub-folders "
      f"→ {res['arb_folders'][:5]}{'...' if len(res['arb_folders'])>5 else ''}")
print(f"  Fixed groups    : {len(res['fixed_folders'])} sub-folders "
      f"→ {res['fixed_folders'][:5]}{'...' if len(res['fixed_folders'])>5 else ''}")

print(f"\n  Arbitrary columns : {res['arb_columns']}")
print(f"  Fixed columns     : {res['fixed_columns']}")

if res["valid"]:
    print("\n  ✓ All checks passed — dataset structure is valid")
else:
    print("\n  ✗ Issues detected:")
    for issue in res["issues"]:
        print(f"    • {issue}")

# =============================================================================
# STEP 6: CHECK IF SUB-FOLDER NAMES MATCH THE EXPECTED DEFAULTS
# =============================================================================

expected_arb   = "Cycled_with_Arbitrary_Uses_Profiles"
expected_fixed = "Cycled_with_Fixed_Current_Profiles"

arb_name_mismatch   = res["arb_name"]   != expected_arb
fixed_name_mismatch = res["fixed_name"] != expected_fixed

# =============================================================================
# STEP 7: PRINT EXACT COPY-PASTE INSTRUCTIONS
# =============================================================================

print("\n" + "=" * 65)
print("COPY-PASTE INSTRUCTIONS FOR battery_analysis_pipeline.py")
print("=" * 65)

# Format path correctly for the OS
system = platform.system()
if system == "Windows":
    path_str = f'r"{validated_root}"'
else:
    path_str = f'"{validated_root}"'

print(f"""
Find this block near the top of battery_analysis_pipeline.py:

  ██  USER CONFIGURATION  ██

Replace the three variables as follows:

  DATASET_ROOT = {path_str}
  ARB_FOLDER   = "{res['arb_name']}"
  FIXED_FOLDER = "{res['fixed_name']}"
""")

if arb_name_mismatch or fixed_name_mismatch:
    print("  ⚠ NOTE: Your folder names differ from the defaults in the script.")
    print("    You MUST update ARB_FOLDER and/or FIXED_FOLDER as shown above,")
    print("    not just DATASET_ROOT.")

# =============================================================================
# STEP 8: FILE COUNT VERIFICATION
# =============================================================================

print("=" * 65)
print("FILE COUNT VERIFICATION")
print("=" * 65)

arb_root_path   = os.path.join(validated_root, res["arb_name"])
fixed_root_path = os.path.join(validated_root, res["fixed_name"])

arb_xlsx   = (glob.glob(os.path.join(arb_root_path,   "*", "*.xlsx")) +
              glob.glob(os.path.join(arb_root_path,   "*", "*.xls")))
fixed_xlsx = (glob.glob(os.path.join(fixed_root_path, "*", "*.xlsx")) +
              glob.glob(os.path.join(fixed_root_path, "*", "*.xls")))

arb_first20   = [f for f in arb_xlsx   if "first20" in f.lower()]
arb_cycles    = [f for f in arb_xlsx   if "first20" not in f.lower()]
fixed_first20 = [f for f in fixed_xlsx if "first20" in f.lower()]
fixed_cycles  = [f for f in fixed_xlsx if "first20" not in f.lower()]

print(f"""
  Arbitrary group:
    Total xlsx files : {len(arb_xlsx)}   (expected 112)
    first20 files    : {len(arb_first20)} (expected 55)
    cycles files     : {len(arb_cycles)}  (expected 55, actual remaining cycles)

  Fixed group:
    Total xlsx files : {len(fixed_xlsx)}  (expected 36)
    first20 files    : {len(fixed_first20)} (expected 18)
    cycles files     : {len(fixed_cycles)}  (expected 18)
""")

if len(arb_xlsx) != 112:
    print(f"  ⚠ Expected 112 arbitrary files, found {len(arb_xlsx)}")
    print("    This may be fine if some batteries have only one file.")
if len(fixed_xlsx) != 36:
    print(f"  ⚠ Expected 36 fixed files, found {len(fixed_xlsx)}")

# =============================================================================
# STEP 9: SAMPLE DATA PREVIEW
# =============================================================================

print("=" * 65)
print("SAMPLE DATA PREVIEW")
print("=" * 65)

try:
    import pandas as pd
    if res["sample_arb_file"]:
        print(f"\n  Arbitrary sample: {os.path.basename(res['sample_arb_file'])}")
        df_prev = pd.read_excel(res["sample_arb_file"], nrows=4)
        df_prev.columns = df_prev.columns.str.strip()
        print(df_prev.to_string(index=False))
except Exception as e:
    print(f"  Could not preview data: {e}")

# =============================================================================
# FINAL SUMMARY
# =============================================================================

print("\n" + "=" * 65)
if res["valid"]:
    print("✓ READY TO RUN battery_analysis_pipeline.py")
    print("  Copy the three lines above into the USER CONFIGURATION section")
    print("  then run:  python battery_analysis_pipeline.py")
else:
    print("✗ ISSUES REMAIN — resolve before running the main pipeline")
print("=" * 65 + "\n")
