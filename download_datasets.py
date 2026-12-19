"""
Kaggle Dataset Auto-Downloader
================================
Downloads all required real-world sports datasets from Kaggle,
extracts them, normalises column names, and saves clean CSVs to data/real/.

PREREQUISITES:
  1. kaggle package installed  →  pip install kaggle
  2. Kaggle API credentials set up. Choose ONE of:
       A) Place kaggle.json at  C:\\Users\\<you>\\.kaggle\\kaggle.json
          Contents: {"username":"YOUR_USERNAME","key":"YOUR_API_KEY"}
       B) Set environment variables:
          set KAGGLE_USERNAME=your_username
          set KAGGLE_KEY=your_api_key

  Get your key at: https://www.kaggle.com/settings  → API → Create New Token

RUN:
  python download_datasets.py
"""

import os, sys, shutil, zipfile, glob, json, subprocess
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.abspath(__file__))
REAL    = os.path.join(BASE, "data", "real")
TMP     = os.path.join(BASE, "data", "_tmp")
os.makedirs(REAL, exist_ok=True)
os.makedirs(TMP,  exist_ok=True)

KAGGLE_EXE = os.path.join(
    os.path.expanduser("~"),
    "AppData", "Roaming", "Python", "Python313", "Scripts", "kaggle.exe"
)
# fallback: use python -m kaggle
def kaggle_cmd(args: list[str]):
    """Run a kaggle CLI command, trying exe then module fallback."""
    if os.path.exists(KAGGLE_EXE):
        cmd = [KAGGLE_EXE] + args
    else:
        cmd = [sys.executable, "-m", "kaggle"] + args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"    [kaggle stderr] {result.stderr.strip()[:300]}")
    return result.returncode == 0


# ── Download helper ─────────────────────────────────────────────────────────────
def download_dataset(slug: str, dest_dir: str) -> bool:
    """Download and unzip a Kaggle dataset."""
    os.makedirs(dest_dir, exist_ok=True)
    print(f"  Downloading  {slug} …")
    ok = kaggle_cmd([
        "datasets", "download", "-d", slug,
        "-p", dest_dir, "--unzip", "--quiet"
    ])
    if ok:
        files = glob.glob(dest_dir + "/**/*", recursive=True)
        csvs  = [f for f in files if f.endswith(".csv")]
        print(f"  ✓  {len(csvs)} CSV file(s) extracted to {dest_dir}")
    else:
        print(f"  ✗  Failed — check credentials or dataset slug")
    return ok


# ══════════════════════════════════════════════════════════════════════════════
#  DATASET DEFINITIONS
#  Each entry: (kaggle_slug, local_subdir, description, min_expected_rows)
# ══════════════════════════════════════════════════════════════════════════════
DATASETS = [
    # Cricket
    (
        "patrickb1912/ipl-complete-dataset-20082020",
        "ipl",
        "IPL Complete Dataset 2008-2020 (matches + deliveries)",
        900,
    ),
    (
        "utkarshtomar736/odi-mens-cricket-match-data-2002-2023",
        "odi",
        "ODI Mens Cricket Match Data 2002-2023",
        1000,
    ),
    # Badminton
    (
        "svenchmie/bwf-worldtour-results",
        "badminton",
        "BWF World Tour Results",
        1000,
    ),
    # Football
    (
        "saife245/english-premier-league",
        "football",
        "English Premier League 2000-2023",
        1000,
    ),
    # Tennis
    (
        "dissfya/atp-tennis-2000-2023daily-pull",
        "tennis_atp",
        "ATP Tennis Matches 2000-2023",
        1000,
    ),
    (
        "dissfya/wta-tennis-2000-2023",
        "tennis_wta",
        "WTA Tennis Matches 2000-2023",
        1000,
    ),
]


# ══════════════════════════════════════════════════════════════════════════════
#  NORMALISATION — maps each dataset's raw columns → standard project columns
# ══════════════════════════════════════════════════════════════════════════════

def normalise_ipl_matches(src_dir: str) -> bool:
    """matches.csv  →  data/real/ipl_matches.csv"""
    candidates = glob.glob(src_dir + "/**/matches.csv", recursive=True)
    if not candidates:
        print("    [warn] matches.csv not found in ipl/")
        return False
    df = pd.read_csv(candidates[0])
    df.columns = [c.strip().lower().replace(" ","_") for c in df.columns]

    # Rename to project standard
    rename = {
        "id":           "match_id",
        "dl_applied":   "duckworth_lewis",
        "win_by_runs":  "win_by_runs",
        "win_by_wickets":"win_by_wickets",
    }
    df.rename(columns=rename, inplace=True)
    if "match_id" not in df.columns and "id" in df.columns:
        df.rename(columns={"id":"match_id"}, inplace=True)

    out = os.path.join(REAL, "ipl_matches.csv")
    df.to_csv(out, index=False)
    print(f"    Saved ipl_matches.csv  ({len(df):,} rows)")
    return True


def normalise_ipl_deliveries(src_dir: str) -> bool:
    """deliveries.csv  →  data/real/ipl_deliveries.csv"""
    candidates = glob.glob(src_dir + "/**/deliveries.csv", recursive=True)
    if not candidates:
        print("    [warn] deliveries.csv not found in ipl/")
        return False
    df = pd.read_csv(candidates[0])
    df.columns = [c.strip().lower().replace(" ","_") for c in df.columns]
    out = os.path.join(REAL, "ipl_deliveries.csv")
    df.to_csv(out, index=False)
    print(f"    Saved ipl_deliveries.csv  ({len(df):,} rows)")
    return True


def normalise_odi(src_dir: str) -> bool:
    csvs = glob.glob(src_dir + "/**/*.csv", recursive=True)
    if not csvs:
        print("    [warn] No CSV found in odi/")
        return False
    df = pd.read_csv(csvs[0])
    df.columns = [c.strip().lower().replace(" ","_") for c in df.columns]
    out = os.path.join(REAL, "odi_matches.csv")
    df.to_csv(out, index=False)
    print(f"    Saved odi_matches.csv  ({len(df):,} rows)")
    return True


def normalise_badminton(src_dir: str) -> bool:
    csvs = glob.glob(src_dir + "/**/*.csv", recursive=True)
    if not csvs:
        print("    [warn] No CSV found in badminton/")
        return False
    # Pick the largest file
    csvs.sort(key=lambda f: os.path.getsize(f), reverse=True)
    df = pd.read_csv(csvs[0])
    df.columns = [c.strip().lower().replace(" ","_") for c in df.columns]
    out = os.path.join(REAL, "badminton_results.csv")
    df.to_csv(out, index=False)
    print(f"    Saved badminton_results.csv  ({len(df):,} rows)")
    return True


def normalise_football(src_dir: str) -> bool:
    csvs = glob.glob(src_dir + "/**/*.csv", recursive=True)
    if not csvs:
        print("    [warn] No CSV found in football/")
        return False
    dfs = []
    for f in csvs:
        try:
            dfs.append(pd.read_csv(f, encoding="latin1"))
        except Exception:
            pass
    if not dfs:
        return False
    df = pd.concat(dfs, ignore_index=True)
    df.columns = [c.strip().lower().replace(" ","_") for c in df.columns]
    df.drop_duplicates(inplace=True)
    out = os.path.join(REAL, "epl_matches.csv")
    df.to_csv(out, index=False)
    print(f"    Saved epl_matches.csv  ({len(df):,} rows)")
    return True


def normalise_tennis(src_dir: str, prefix: str, out_name: str) -> bool:
    csvs = glob.glob(src_dir + "/**/*.csv", recursive=True)
    if not csvs:
        print(f"    [warn] No CSV found in {src_dir}")
        return False
    dfs = []
    for f in csvs:
        try:
            tmp = pd.read_csv(f, encoding="latin1", low_memory=False)
            dfs.append(tmp)
        except Exception:
            pass
    if not dfs:
        return False
    df = pd.concat(dfs, ignore_index=True)
    df.columns = [c.strip().lower().replace(" ","_") for c in df.columns]
    df.drop_duplicates(inplace=True)
    out = os.path.join(REAL, out_name)
    df.to_csv(out, index=False)
    print(f"    Saved {out_name}  ({len(df):,} rows)")
    return True


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def check_credentials() -> bool:
    """Check if Kaggle credentials are available."""
    kaggle_json = os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")
    env_user    = os.environ.get("KAGGLE_USERNAME")
    env_key     = os.environ.get("KAGGLE_KEY")

    if os.path.exists(kaggle_json):
        with open(kaggle_json) as f:
            data = json.load(f)
        if data.get("username") and data.get("key"):
            print(f"  ✓  Kaggle credentials found: {kaggle_json}")
            print(f"     Username: {data['username']}")
            return True

    if env_user and env_key:
        print(f"  ✓  Kaggle credentials from environment variables")
        return True

    print("""
  ✗  Kaggle credentials NOT found.

  To set them up:
  ─────────────────────────────────────────────────────────
  1. Go to  https://www.kaggle.com/settings
  2. Scroll to API section → click "Create New Token"
  3. This downloads kaggle.json — place it at:
       C:\\Users\\KRISHNA KARTHIK\\.kaggle\\kaggle.json
  ─────────────────────────────────────────────────────────
  Then re-run this script:  python download_datasets.py
    """)
    return False


def print_summary():
    """Show what was saved."""
    print("\n" + "="*60)
    print("  DOWNLOADED FILES IN data/real/")
    print("="*60)
    csvs = glob.glob(REAL + "/*.csv")
    total = 0
    if not csvs:
        print("  (none yet)")
    for f in sorted(csvs):
        df    = pd.read_csv(f, nrows=0)
        rows  = sum(1 for _ in open(f, encoding="utf-8", errors="ignore")) - 1
        name  = os.path.basename(f)
        print(f"  {name:<40} {rows:>8,} rows  ×  {len(df.columns):>3} cols")
        total += rows
    print(f"\n  TOTAL REAL RECORDS : {total:,}")


if __name__ == "__main__":
    print("="*60)
    print("  SPORTS ANALYTICS — Kaggle Dataset Downloader")
    print("="*60)

    if not check_credentials():
        sys.exit(1)

    results = {}
    for slug, subdir, desc, min_rows in DATASETS:
        dest = os.path.join(TMP, subdir)
        print(f"\n[{desc}]")
        ok = download_dataset(slug, dest)
        results[subdir] = ok

    print("\n" + "="*60)
    print("  NORMALISING & SAVING TO data/real/")
    print("="*60)

    ipl_dir  = os.path.join(TMP, "ipl")
    odi_dir  = os.path.join(TMP, "odi")
    bad_dir  = os.path.join(TMP, "badminton")
    fb_dir   = os.path.join(TMP, "football")
    atp_dir  = os.path.join(TMP, "tennis_atp")
    wta_dir  = os.path.join(TMP, "tennis_wta")

    normalise_ipl_matches(ipl_dir)
    normalise_ipl_deliveries(ipl_dir)
    normalise_odi(odi_dir)
    normalise_badminton(bad_dir)
    normalise_football(fb_dir)
    normalise_tennis(atp_dir, "atp", "atp_matches.csv")
    normalise_tennis(wta_dir, "wta", "wta_matches.csv")

    print_summary()

    print("""
  ─────────────────────────────────────────────────────────
  Next step:
    Once all files are in data/real/, run:
      python wire_real_data.py
    This rebuilds the preprocessing pipeline using the
    real downloaded data instead of the generated data.
  ─────────────────────────────────────────────────────────
    """)
