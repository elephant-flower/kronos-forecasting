import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def calculate_ytm_from_t2606_futures(settlement_date: datetime, futures_price: float) -> Tuple[float, float, float]:
    """
    适配T2606合约CTD券（250025.IB）的YTM计算函数
    已100%匹配财政部官方公告的债券参数，修正付息频率、到期日、付息日逻辑
    """
    # ==================== 250025.IB 官方固定参数（财政部公告核验）====================
    COUPON_RATE = 0.0166       # 票面利率 1.66%（财政部官方公告）
    MATURITY_DATE = datetime(2032, 12, 25)  # 到期日 2032年12月25日（财政部官方公告）
    CF = 0.9219                 # T2606合约转换因子 0.9219（iFinD+中金所官方数据）
    FREQ = 1                    # 年付息次数：1次/年（按年付息，财政部官方公告）
    COUPON_DAY = 25             # 固定付息日：每年12月25日
    COUPON_MONTH = 12           # 固定付息月份：12月

    # ---------------------- 1. 计算应计利息 AI ----------------------
    # 适配按年付息规则，确定上一个付息日
    year = settlement_date.year
    month = settlement_date.month
    day = settlement_date.day

    # 确定上一个付息日：每年12月25日
    if (month < COUPON_MONTH) or (month == COUPON_MONTH and day < COUPON_DAY):
        # 结算日在当年付息日之前，上一个付息日为去年12月25日
        prev_coupon_date = datetime(year - 1, COUPON_MONTH, COUPON_DAY)
    else:
        # 结算日在当年付息日之后，上一个付息日为当年12月25日
        prev_coupon_date = datetime(year, COUPON_MONTH, COUPON_DAY)

    # 下一个付息日（上一个付息日+1年）
    next_coupon_date = datetime(prev_coupon_date.year + 1, COUPON_MONTH, COUPON_DAY)

    # 计算应计利息（按年付息规则）
    days_since_last = (settlement_date - prev_coupon_date).days
    days_in_period = (next_coupon_date - prev_coupon_date).days
    coupon_per_period = (COUPON_RATE * 100) / FREQ  # 按年付息，每期利息=全年利息
    ai = (days_since_last / days_in_period) * coupon_per_period

    # ---------------------- 2. 反推债券净价 ----------------------
    # 全价=期货价×转换因子+应计利息，净价=全价-应计利息，抵消后简化为 期货价×转换因子
    clean_price = futures_price * CF

    # ---------------------- 3. 构建债券完整现金流序列 ----------------------
    cash_flows = []
    cf_dates = []

    # 生成从下一个付息日到到期日的完整付息日序列（按年付息）
    temp_date = next_coupon_date
    while temp_date <= MATURITY_DATE:
        cf_dates.append(temp_date)
        # 迭代下一个付息日（+1年）
        temp_date = datetime(temp_date.year + 1, COUPON_MONTH, COUPON_DAY)

    # 构建现金流：每期支付年利息，最后一期叠加本金100元
    cash_flows = [coupon_per_period] * len(cf_dates)
    if cash_flows:
        cash_flows[-1] += 100  # 最后一期还本付息

    # 计算每笔现金流距离结算日的年数
    times = [(d - settlement_date).days / 365.0 for d in cf_dates]

    # ---------------------- 4. 二分法求解到期收益率YTM ----------------------
    def pv_from_ytm(ytm):
        """给定年化YTM，计算债券净价的现值，用于方程求解"""
        period_rate = ytm / FREQ
        pv = 0.0
        for t, cf in zip(times, cash_flows):
            pv += cf / (1 + period_rate) ** (t * FREQ)
        return pv

    # 二分法求解YTM，避免依赖scipy
    low, high = 0.0001, 0.15
    f_low = pv_from_ytm(low) - clean_price
    f_high = pv_from_ytm(high) - clean_price
    if np.isnan(f_low) or np.isnan(f_high) or f_low * f_high > 0:
        ytm = np.nan
    else:
        for _ in range(100):
            mid = 0.5 * (low + high)
            f_mid = pv_from_ytm(mid) - clean_price
            if abs(f_mid) < 1e-10:
                break
            if f_low * f_mid <= 0:
                high = mid
                f_high = f_mid
            else:
                low = mid
                f_low = f_mid
        ytm = 0.5 * (low + high)

    return ytm, clean_price, ai


def _load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def _resolve_column(columns, candidates, role_name: str) -> str:
    for c in candidates:
        if c in columns:
            return c
    raise ValueError(f"Missing {role_name} column. Candidates: {candidates}")


def load_kronos_compare(compare_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(compare_csv)
    needed = {"timestamps", "actual_close", "pred_close"}
    if not needed.issubset(df.columns):
        raise ValueError(
            f"{compare_csv} must contain columns {sorted(needed)}, got {df.columns.tolist()}"
        )

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df["timestamps"], errors="coerce")
    out["actual_close"] = pd.to_numeric(df["actual_close"], errors="coerce")
    out["pred_close"] = pd.to_numeric(df["pred_close"], errors="coerce")
    out = out.dropna(subset=["date", "actual_close", "pred_close"]).sort_values("date").reset_index(drop=True)
    return out


def load_pred_only(pred_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(pred_csv)
    needed = {"timestamps", "close"}
    if not needed.issubset(df.columns):
        raise ValueError(f"{pred_csv} must contain columns {sorted(needed)}, got {df.columns.tolist()}")

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df["timestamps"], errors="coerce")
    out["pred_close"] = pd.to_numeric(df["close"], errors="coerce")
    out = out.dropna(subset=["date", "pred_close"]).sort_values("date").reset_index(drop=True)
    return out


def load_actual_close_from_kline(actual_kline_csv: Path) -> pd.DataFrame:
    raw = pd.read_csv(actual_kline_csv)
    date_col = _resolve_column(raw.columns, ["日期", "交易日", "date", "timestamp", "timestamps"], "date")
    close_col = _resolve_column(raw.columns, ["收盘价", "close"], "actual close")

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(raw[date_col], errors="coerce")
    out["actual_close"] = pd.to_numeric(raw[close_col], errors="coerce")
    out = out.dropna(subset=["date", "actual_close"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
    out = out.reset_index(drop=True)
    return out


def load_10y_yield(yield_path: Path) -> pd.DataFrame:
    raw = _load_table(yield_path)

    date_col = _resolve_column(raw.columns, ["指标名称", "日期", "交易日", "date", "timestamp"], "yield date")
    value_col = _resolve_column(
        raw.columns,
        ["中债国债到期收益率:10年", "十年期国债收益率", "yield", "close"],
        "10y yield",
    )

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(raw[date_col], format="mixed", errors="coerce")
    out["yield_10y_real_pct"] = pd.to_numeric(raw[value_col], errors="coerce")

    # Excel 中前两行常有“频率/单位”等文本，转日期与数值会失败，这里统一过滤。
    out = out.dropna(subset=["date", "yield_10y_real_pct"]).sort_values("date").reset_index(drop=True)
    return out


def build_implied_yield_df(compare_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in compare_df.iterrows():
        dt = r["date"]
        pred_close = float(r["pred_close"])
        actual_close = float(r["actual_close"])

        pred_ytm, pred_clean, pred_ai = calculate_ytm_from_t2606_futures(dt.to_pydatetime(), pred_close)
        actual_ytm, actual_clean, actual_ai = calculate_ytm_from_t2606_futures(dt.to_pydatetime(), actual_close)

        rows.append(
            {
                "date": dt,
                "pred_close": pred_close,
                "actual_close": actual_close,
                "pred_clean_price": pred_clean,
                "actual_clean_price": actual_clean,
                "pred_ai": pred_ai,
                "actual_ai": actual_ai,
                "pred_implied_ytm_pct": pred_ytm * 100.0 if np.isfinite(pred_ytm) else np.nan,
                "actual_implied_ytm_pct": actual_ytm * 100.0 if np.isfinite(actual_ytm) else np.nan,
            }
        )

    out = pd.DataFrame(rows)
    out["implied_ytm_error_bp"] = (out["pred_implied_ytm_pct"] - out["actual_implied_ytm_pct"]) * 100.0
    return out


def plot_yield_compare(merged_df: pd.DataFrame, output_png: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 6))

    x = pd.to_datetime(merged_df["date"])
    ax.plot(x, merged_df["yield_10y_real_pct"], color="#1f77b4", linewidth=2.0, marker="o", label="CCDC 10Y Yield (%)")
    ax.plot(
        x,
        merged_df["pred_implied_ytm_pct"],
        color="#d62728",
        linewidth=2.0,
        marker="s",
        linestyle="--",
        label="Implied YTM from Kronos Pred Close (%)",
    )
    ax.plot(
        x,
        merged_df["actual_implied_ytm_pct"],
        color="#2ca02c",
        linewidth=1.8,
        marker="^",
        linestyle=":",
        label="Implied YTM from Actual Main Contract Close (%)",
    )

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Yield (%)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.autofmt_xdate(rotation=25)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=160)
    plt.close(fig)


def run_pipeline(compare_df: pd.DataFrame, yield_xlsx: Path, output_dir: Path) -> Tuple[Path, Path, pd.DataFrame]:
    implied_df = build_implied_yield_df(compare_df)
    yield_df = load_10y_yield(yield_xlsx)

    merged = implied_df.merge(yield_df, on="date", how="left")
    merged["pred_vs_real_yield_error_bp"] = (merged["pred_implied_ytm_pct"] - merged["yield_10y_real_pct"]) * 100.0
    merged["actual_vs_real_yield_error_bp"] = (merged["actual_implied_ytm_pct"] - merged["yield_10y_real_pct"]) * 100.0

    out_csv = output_dir / "kronos_pred_close_to_10y_yield_compare.csv"
    out_png = output_dir / "kronos_pred_close_to_10y_yield_compare.png"

    output_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False, encoding="utf-8-sig")
    plot_yield_compare(
        merged_df=merged,
        output_png=out_png,
        title="Kronos Predicted Close -> Implied YTM vs CCDC 10Y Yield",
    )
    return out_csv, out_png, merged


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert Kronos futures close predictions to implied YTM and compare with CCDC 10Y yield."
    )
    parser.add_argument(
        "--pred-csv",
        default="./Kronos/figures/kronos_original_5d_pred_last10.csv",
        help="Kronos prediction csv containing timestamps and close",
    )
    parser.add_argument(
        "--actual-kline-csv",
        default="./十年国债主连.csv",
        help="Main contract csv containing date and actual close",
    )
    parser.add_argument(
        "--compare-csv",
        default="",
        help="Optional compare csv containing timestamps, actual_close, pred_close. If provided, pred-csv and actual-kline-csv are ignored.",
    )
    parser.add_argument(
        "--yield-xlsx",
        default="./中债国债到期收益率10年.xlsx",
        help="CCDC 10Y yield excel",
    )
    parser.add_argument(
        "--output-dir",
        default="./Kronos/figures",
        help="Output directory for converted csv and chart",
    )

    args = parser.parse_args()

    pred_csv = Path(args.pred_csv)
    actual_kline_csv = Path(args.actual_kline_csv)
    compare_csv = Path(args.compare_csv) if args.compare_csv.strip() else None
    yield_xlsx = Path(args.yield_xlsx)
    output_dir = Path(args.output_dir)

    if not yield_xlsx.exists():
        raise FileNotFoundError(f"yield xlsx not found: {yield_xlsx}")

    if compare_csv is not None:
        if not compare_csv.exists():
            raise FileNotFoundError(f"compare csv not found: {compare_csv}")
        compare_df = load_kronos_compare(compare_csv)
        compare_source = str(compare_csv)
    else:
        if not pred_csv.exists():
            raise FileNotFoundError(f"pred csv not found: {pred_csv}")
        if not actual_kline_csv.exists():
            raise FileNotFoundError(f"actual kline csv not found: {actual_kline_csv}")
        pred_df = load_pred_only(pred_csv)
        actual_df = load_actual_close_from_kline(actual_kline_csv)
        compare_df = pred_df.merge(actual_df, on="date", how="left")
        compare_df = compare_df.dropna(subset=["actual_close", "pred_close"]).reset_index(drop=True)
        compare_source = f"pred={pred_csv}; actual={actual_kline_csv}"

    out_csv, out_png, merged_df = run_pipeline(compare_df=compare_df, yield_xlsx=yield_xlsx, output_dir=output_dir)

    print("===== Conversion & Compare Completed =====")
    print(f"input compare source: {compare_source}")
    print(f"input yield xlsx:  {yield_xlsx}")
    print(f"output compare csv:{out_csv}")
    print(f"output plot png:   {out_png}")
    print("Preview:")
    show_cols = [
        "date",
        "actual_close",
        "pred_close",
        "actual_implied_ytm_pct",
        "pred_implied_ytm_pct",
        "yield_10y_real_pct",
        "pred_vs_real_yield_error_bp",
    ]
    print(merged_df[show_cols].to_string(index=False))