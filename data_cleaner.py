#!/usr/bin/env python3
"""
data_cleaner.py
---------------
A command-line data cleaning tool for CSV and JSON files.

Usage:
    python data_cleaner.py input.csv
    python data_cleaner.py input.json --output cleaned.json
    python data_cleaner.py input.csv --fill-missing mean --drop-duplicates --normalize-case

Options:
    --output, -o        Output file path (default: <input>_cleaned.<ext>)
    --drop-duplicates   Remove duplicate rows
    --drop-empty-cols   Drop columns that are entirely empty
    --fill-missing      Strategy for filling missing values: drop | mean | median | mode | <value>
    --normalize-case    Normalize all string columns to lowercase
    --strip-whitespace  Strip leading/trailing whitespace from strings (on by default)
    --no-strip          Disable whitespace stripping
    --date-cols         Comma-separated list of columns to parse and normalize as dates
    --report            Print a detailed change report (on by default)
    --quiet             Suppress the change report
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

try:
    import pandas as pd
except ImportError:
    sys.exit("❌  pandas is required. Install it with: pip install pandas")


# ─── Cleaning Engine ──────────────────────────────────────────────────────────

def load_file(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path)
    elif ext in (".json", ".jsonl"):
        return pd.read_json(path)
    elif ext in (".tsv", ".txt"):
        return pd.read_csv(path, sep="\t")
    else:
        sys.exit(f"❌  Unsupported file type: {ext}  (supported: .csv, .json, .tsv)")


def save_file(df: pd.DataFrame, path: Path) -> None:
    ext = path.suffix.lower()
    if ext == ".csv":
        df.to_csv(path, index=False)
    elif ext in (".json", ".jsonl"):
        df.to_json(path, orient="records", indent=2)
    elif ext in (".tsv", ".txt"):
        df.to_csv(path, sep="\t", index=False)
    else:
        df.to_csv(path, index=False)


def clean(
    df: pd.DataFrame,
    strip_whitespace: bool = True,
    drop_duplicates: bool = False,
    drop_empty_cols: bool = False,
    fill_missing: Optional[str] = None,
    normalize_case: bool = False,
    date_cols: Optional[list] = None,
) -> tuple[pd.DataFrame, dict]:
    """Run all cleaning steps and return (cleaned_df, report_dict)."""
    report = {}
    original_shape = df.shape

    # 1. Strip whitespace from string columns
    if strip_whitespace:
        changed = 0
        for col in df.select_dtypes(include="object").columns:
            before = df[col].copy()
            df[col] = df[col].str.strip()
            changed += (before != df[col]).sum()
        report["whitespace_cells_cleaned"] = int(changed)

    # 2. Drop fully empty columns
    if drop_empty_cols:
        empty_cols = df.columns[df.isna().all()].tolist()
        df.drop(columns=empty_cols, inplace=True)
        report["empty_columns_dropped"] = empty_cols

    # 3. Handle missing values
    if fill_missing:
        missing_before = int(df.isna().sum().sum())
        if fill_missing == "drop":
            df.dropna(inplace=True)
        elif fill_missing == "mean":
            df.fillna(df.select_dtypes(include="number").mean(), inplace=True)
        elif fill_missing == "median":
            df.fillna(df.select_dtypes(include="number").median(), inplace=True)
        elif fill_missing == "mode":
            for col in df.columns:
                mode = df[col].mode()
                if not mode.empty:
                    df[col].fillna(mode[0], inplace=True)
        else:
            df.fillna(fill_missing, inplace=True)
        missing_after = int(df.isna().sum().sum())
        report["missing_values_before"] = missing_before
        report["missing_values_after"] = missing_after
        report["missing_values_filled"] = missing_before - missing_after

    # 4. Drop duplicate rows
    if drop_duplicates:
        dupes = int(df.duplicated().sum())
        df.drop_duplicates(inplace=True)
        report["duplicate_rows_removed"] = dupes

    # 5. Normalize string casing
    if normalize_case:
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].str.lower()
        report["columns_lowercased"] = list(df.select_dtypes(include="object").columns)

    # 6. Parse and normalize date columns
    if date_cols:
        normalized = []
        failed = []
        for col in date_cols:
            if col not in df.columns:
                failed.append(f"{col} (not found)")
                continue
            try:
                df[col] = pd.to_datetime(df[col], infer_datetime_format=True)
                df[col] = df[col].dt.strftime("%Y-%m-%d")
                normalized.append(col)
            except Exception as e:
                failed.append(f"{col} ({e})")
        report["date_columns_normalized"] = normalized
        if failed:
            report["date_columns_failed"] = failed

    report["rows_before"] = original_shape[0]
    report["cols_before"] = original_shape[1]
    report["rows_after"] = df.shape[0]
    report["cols_after"] = df.shape[1]

    return df, report


# ─── Report Printer ───────────────────────────────────────────────────────────

def print_report(report: dict, input_path: Path, output_path: Path) -> None:
    print("\n" + "─" * 52)
    print("  🧹  Data Cleaner — Summary Report")
    print("─" * 52)
    print(f"  Input  : {input_path}")
    print(f"  Output : {output_path}")
    print("─" * 52)
    print(f"  Shape  : {report['rows_before']}r × {report['cols_before']}c  →  "
          f"{report['rows_after']}r × {report['cols_after']}c")

    if "whitespace_cells_cleaned" in report:
        print(f"  Whitespace cells cleaned : {report['whitespace_cells_cleaned']}")

    if "empty_columns_dropped" in report:
        cols = report["empty_columns_dropped"]
        label = ", ".join(cols) if cols else "none"
        print(f"  Empty columns dropped    : {len(cols)}  [{label}]")

    if "missing_values_before" in report:
        print(f"  Missing values before    : {report['missing_values_before']}")
        print(f"  Missing values after     : {report['missing_values_after']}")
        print(f"  Missing values filled    : {report['missing_values_filled']}")

    if "duplicate_rows_removed" in report:
        print(f"  Duplicate rows removed   : {report['duplicate_rows_removed']}")

    if "columns_lowercased" in report:
        print(f"  Columns lowercased       : {len(report['columns_lowercased'])}")

    if "date_columns_normalized" in report:
        print(f"  Date columns normalized  : {', '.join(report['date_columns_normalized']) or 'none'}")

    if "date_columns_failed" in report:
        print(f"  Date columns failed      : {', '.join(report['date_columns_failed'])}")

    print("─" * 52)
    print("  ✅  Done.\n")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Clean CSV / JSON / TSV data files from the command line.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("input", type=Path, help="Path to the input data file")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="Output file path (default: <input>_cleaned.<ext>)")
    p.add_argument("--drop-duplicates", action="store_true",
                   help="Remove duplicate rows")
    p.add_argument("--drop-empty-cols", action="store_true",
                   help="Drop columns that are entirely empty")
    p.add_argument("--fill-missing", metavar="STRATEGY",
                   help="How to fill missing values: drop | mean | median | mode | <literal value>")
    p.add_argument("--normalize-case", action="store_true",
                   help="Lowercase all string column values")
    p.add_argument("--no-strip", action="store_true",
                   help="Disable automatic whitespace stripping")
    p.add_argument("--date-cols", metavar="COL1,COL2",
                   help="Comma-separated column names to parse as dates (YYYY-MM-DD output)")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress the summary report")
    return p


def main() -> None:
    args = build_parser().parse_args()

    input_path: Path = args.input.expanduser().resolve()
    if not input_path.exists():
        sys.exit(f"❌  File not found: {input_path}")

    output_path: Path = args.output or input_path.with_stem(input_path.stem + "_cleaned")

    date_cols = [c.strip() for c in args.date_cols.split(",")] if args.date_cols else None

    print(f"📂  Loading {input_path.name} ...")
    df = load_file(input_path)

    print("🔧  Cleaning ...")
    df_clean, report = clean(
        df,
        strip_whitespace=not args.no_strip,
        drop_duplicates=args.drop_duplicates,
        drop_empty_cols=args.drop_empty_cols,
        fill_missing=args.fill_missing,
        normalize_case=args.normalize_case,
        date_cols=date_cols,
    )

    save_file(df_clean, output_path)

    if not args.quiet:
        print_report(report, input_path, output_path)
    else:
        print(f"✅  Saved to {output_path}")


if __name__ == "__main__":
    main()
