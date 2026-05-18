import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_FUTURES_PATH = PROJECT_ROOT / "十年国债主连.csv"
DEFAULT_YIELD_PATH = PROJECT_ROOT / "中债国债到期收益率10年.xlsx"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "bond_yield_finetune.csv"


def resolve_column(columns, candidates, role_name):
    for c in candidates:
        if c in columns:
            return c
    raise ValueError(f"Missing {role_name} column. Candidates: {candidates}")


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    return pd.read_csv(path)


def parse_date(series: pd.Series) -> pd.Series:
    as_text = series.astype(str).str.strip()
    if as_text.str.fullmatch(r"\d{8}").all():
        return pd.to_datetime(as_text, format="%Y%m%d", errors="coerce")
    return pd.to_datetime(series, errors="coerce")


def main():
    parser = argparse.ArgumentParser(description="Build Kronos finetune CSV with futures features and 10Y yield target")
    parser.add_argument("--futures-input", default=str(DEFAULT_FUTURES_PATH), help="Futures feature file path (csv/xlsx)")
    parser.add_argument("--yield-input", default=str(DEFAULT_YIELD_PATH), help="Yield file path (csv/xlsx)")
    parser.add_argument("--yield-column", default="中债国债到期收益率:10年", help="Yield column name")
    parser.add_argument("--yield-date-column", default="指标名称", help="Yield date column name")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Output CSV path")
    args = parser.parse_args()

    futures_path = Path(args.futures_input)
    yield_path = Path(args.yield_input)
    output_path = Path(args.output)

    if not futures_path.exists():
        raise FileNotFoundError(f"Futures input not found: {futures_path}")
    if not yield_path.exists():
        raise FileNotFoundError(f"Yield input not found: {yield_path}")

    fdf = load_table(futures_path)
    ydf = load_table(yield_path)

    f_date_col = resolve_column(fdf.columns, ["日期", "交易日", "date", "timestamp"], "futures date")
    f_open_col = resolve_column(fdf.columns, ["开盘价", "open"], "futures open")
    f_high_col = resolve_column(fdf.columns, ["最高价", "high"], "futures high")
    f_low_col = resolve_column(fdf.columns, ["最低价", "low"], "futures low")
    f_close_col = resolve_column(fdf.columns, ["收盘价", "close"], "futures close")
    f_volume_col = resolve_column(fdf.columns, ["成交量", "volume"], "futures volume")

    futures = pd.DataFrame()
    futures["date"] = parse_date(fdf[f_date_col])
    futures["open"] = pd.to_numeric(fdf[f_open_col], errors="coerce")
    futures["high"] = pd.to_numeric(fdf[f_high_col], errors="coerce")
    futures["low"] = pd.to_numeric(fdf[f_low_col], errors="coerce")
    futures["futures_close"] = pd.to_numeric(fdf[f_close_col], errors="coerce")
    futures["volume"] = pd.to_numeric(fdf[f_volume_col], errors="coerce")

    amount_src = None
    for c in ["持仓量", "open_interest", "oi", "成交额", "amount"]:
        if c in fdf.columns:
            amount_src = pd.to_numeric(fdf[c], errors="coerce")
            break
    if amount_src is None:
        amount_src = futures["volume"] * futures["futures_close"]
    futures["amount"] = pd.to_numeric(amount_src, errors="coerce")

    futures = futures.dropna(subset=["date", "open", "high", "low", "futures_close", "volume", "amount"])
    futures = futures.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    y_date_col = args.yield_date_column or resolve_column(ydf.columns, ["日期", "交易日", "date", "timestamp", "指标名称"], "yield date")
    y_col = args.yield_column or resolve_column(ydf.columns, ["中债国债到期收益率:10年", "十年期国债收益率", "yield", "close"], "yield value")

    yields = pd.DataFrame()
    yields["date"] = pd.to_datetime(ydf[y_date_col], format="mixed", errors="coerce")
    yields["target_yield"] = pd.to_numeric(ydf[y_col], errors="coerce")
    yields = yields.dropna(subset=["date", "target_yield"])
    yields = yields.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    merged = futures.merge(yields, on="date", how="inner")
    if merged.empty:
        raise ValueError("Merged dataset is empty. Please check date overlap between futures and yield files.")

    # Kronos CSV finetune format. Keep futures features; map target yield into close.
    out = pd.DataFrame()
    out["timestamps"] = merged["date"].dt.strftime("%Y-%m-%d")
    out["open"] = merged["open"].astype(float)
    out["high"] = merged["high"].astype(float)
    out["low"] = merged["low"].astype(float)
    out["close"] = merged["target_yield"].astype(float)
    out["volume"] = merged["volume"].astype(float)
    out["amount"] = merged["amount"].astype(float)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Output: {output_path}")
    print(f"Rows: {len(out)}")
    print(f"Date range: {out['timestamps'].iloc[0]} -> {out['timestamps'].iloc[-1]}")
    print(f"Yield range: {out['close'].min():.6f} -> {out['close'].max():.6f}")


if __name__ == "__main__":
    main()
