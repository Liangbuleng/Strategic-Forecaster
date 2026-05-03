from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert sales records to the wide CSV format used by KECFF."
    )
    parser.add_argument("--input", required=True, help="Input CSV/Excel file.")
    parser.add_argument("--output", default="_Dataset/rawdata.csv", help="Output wide CSV.")
    parser.add_argument("--date-col", default="date", help="Date column name.")
    parser.add_argument("--item-col", default="product", help="Product/SKU/category column name.")
    parser.add_argument("--value-col", default="sales", help="Sales/value column name.")
    parser.add_argument(
        "--freq",
        default=None,
        help="Optional pandas frequency such as D, W, M. Missing periods are filled with 0.",
    )
    parser.add_argument(
        "--sheet",
        default=None,
        help="Excel sheet name. Leave empty to read the first sheet.",
    )
    return parser.parse_args()


def read_table(path: Path, sheet: str | None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet or 0)
    return pd.read_csv(path)


def main() -> None:
    args = parse_args()
    src = Path(args.input)
    out = Path(args.output)

    df = read_table(src, args.sheet)
    required = {args.date_col, args.item_col, args.value_col}
    missing = required.difference(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")

    df = df[[args.date_col, args.item_col, args.value_col]].copy()
    df[args.date_col] = pd.to_datetime(df[args.date_col])
    df[args.value_col] = pd.to_numeric(df[args.value_col], errors="coerce").fillna(0)

    wide = df.pivot_table(
        index=args.date_col,
        columns=args.item_col,
        values=args.value_col,
        aggfunc="sum",
        fill_value=0,
    ).sort_index()

    if args.freq:
        full_index = pd.date_range(wide.index.min(), wide.index.max(), freq=args.freq)
        wide = wide.reindex(full_index, fill_value=0)
        wide.index.name = args.date_col

    wide = wide.reset_index().rename(columns={args.date_col: "date"})
    out.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(out, index=False)
    print(f"Wrote {out} with {len(wide)} rows and {len(wide.columns) - 1} series.")


if __name__ == "__main__":
    main()

