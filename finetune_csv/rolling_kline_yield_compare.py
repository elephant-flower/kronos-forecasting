import argparse
import sys
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from model import Kronos, KronosPredictor, KronosTokenizer
from postprocess_bond_returns import calculate_ytm_from_t2606_futures, load_10y_yield
from predict_original_kline_last10_plot import (
    DEFAULT_INPUT_PATH,
    load_kline_input,
    make_prediction_window,
    plot_history_and_prediction,
)


def _find_exact_index(df: pd.DataFrame, target_date: pd.Timestamp) -> int:
    matched = df.index[df["timestamps"] == target_date].tolist()
    if len(matched) == 0:
        raise ValueError(f"Date {target_date.date()} not found in kline data.")
    return int(matched[0])


def _build_split_indices(start_idx: int, end_idx: int, step: int, pred_len: int) -> List[int]:
    if step <= 0:
        raise ValueError("window-step must be > 0")
    if pred_len <= 0:
        raise ValueError("pred-len must be > 0")

    # Base schedule: start from start_idx and move every `step` trading days.
    starts = list(range(start_idx, end_idx + 1, step))

    # Force coverage of end-date with a full pred_len window when possible.
    last_start = end_idx - pred_len + 1
    if last_start >= start_idx:
        if len(starts) == 0 or starts[-1] != last_start:
            starts.append(last_start)
    # Deduplicate and keep chronological order.
    starts = sorted(set(starts))
    return starts


def plot_yield_compare(merged_df: pd.DataFrame, output_png: Path) -> None:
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

    ax.set_title("Rolling 5-Day Windows: Implied YTM vs CCDC 10Y Yield")
    ax.set_xlabel("Date")
    ax.set_ylabel("Yield (%)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.autofmt_xdate(rotation=25)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Rolling-window Kronos K-line plotting and close->yield comparison. "
            "Generate a series of K-line images and one continuous yield comparison chart."
        )
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Input CSV/XLSX with OHLCV")
    parser.add_argument("--yield-xlsx", default=str(WORKSPACE_ROOT / "中债国债到期收益率10年.xlsx"), help="CCDC 10Y yield excel")
    parser.add_argument("--tokenizer", default="NeoQuasar/Kronos-Tokenizer-2k", help="Tokenizer path or HF id")
    parser.add_argument("--model", default="NeoQuasar/Kronos-mini", help="Model path or HF id")
    parser.add_argument("--max-context", type=int, default=512, help="Kronos predictor max context")

    parser.add_argument("--lookback", type=int, default=215, help="Lookback window")
    parser.add_argument("--pred-len", type=int, default=5, help="Prediction length for each rolling window")
    parser.add_argument("--window-step", type=int, default=5, help="Step between rolling window start indices in trading days")
    parser.add_argument("--start-date", default="2026-02-25", help="Rolling forecast start date (inclusive)")
    parser.add_argument("--end-date", default="2026-03-23", help="Rolling forecast end date (inclusive)")

    parser.add_argument(
        "--history-plot-days",
        type=int,
        default=215,
        help="History days shown in each kline plot (effective value is max(history-plot-days, lookback))",
    )
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.9, help="Sampling top-p")
    parser.add_argument("--sample-count", type=int, default=1, help="Sampling paths to average")

    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "figures" / "rolling_215x5_20260225_20260323"),
        help="Output directory",
    )

    args = parser.parse_args()

    in_path = Path(args.input)
    yield_xlsx = Path(args.yield_xlsx)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")
    if not yield_xlsx.exists():
        raise FileNotFoundError(f"Yield xlsx not found: {yield_xlsx}")

    kline_df = load_kline_input(in_path)
    start_date = pd.to_datetime(args.start_date)
    end_date = pd.to_datetime(args.end_date)

    start_idx = _find_exact_index(kline_df, start_date)
    end_idx = _find_exact_index(kline_df, end_date)

    if start_idx < args.lookback:
        raise ValueError(
            f"Not enough history before start-date. start_idx={start_idx}, lookback={args.lookback}"
        )
    if start_idx > end_idx:
        raise ValueError("start-date must be <= end-date")

    print(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer)
    print(f"Loading model: {args.model}")
    model = Kronos.from_pretrained(args.model)
    predictor = KronosPredictor(model, tokenizer, max_context=args.max_context)

    split_indices = _build_split_indices(start_idx, end_idx, args.window_step, args.pred_len)
    plot_history_days = max(args.history_plot_days, args.lookback)
    print(f"Using model lookback={args.lookback}, plotted_history_days={plot_history_days}")

    rows = []
    all_pred_rows = []

    for win_id, split_idx in enumerate(split_indices, start=1):
        if split_idx > end_idx:
            break
        # Ensure each window has full pred-len and stays inside requested end-date
        target_end_idx = split_idx + args.pred_len - 1
        if target_end_idx >= len(kline_df):
            break

        actual_df, pred_df = make_prediction_window(
            predictor=predictor,
            kline_df=kline_df,
            split_idx=split_idx,
            lookback=args.lookback,
            pred_len=args.pred_len,
            temperature=args.temperature,
            top_p=args.top_p,
            sample_count=args.sample_count,
        )

        # Plot each rolling window in the same style as kronos_original_5d_history_vs_pred10_kline.png
        history_start = max(0, split_idx - plot_history_days)
        history_plot_df = kline_df.iloc[history_start: split_idx + args.pred_len].reset_index(drop=True)
        actual_plot_df = actual_df.reset_index(drop=True)

        window_start = pd.to_datetime(actual_df["timestamps"].iloc[0]).strftime("%Y%m%d")
        window_end = pd.to_datetime(actual_df["timestamps"].iloc[-1]).strftime("%Y%m%d")
        kline_png = output_dir / f"kronos_rolling_win_{win_id:02d}_{window_start}_{window_end}_kline.png"
        plot_history_and_prediction(history_plot_df, actual_plot_df, pred_df, kline_png)

        print(f"Saved kline plot: {kline_png}")

        win_compare = pd.DataFrame(
            {
                "date": pd.to_datetime(actual_df["timestamps"]),
                "actual_close": pd.to_numeric(actual_df["close"], errors="coerce"),
                "pred_close": pd.to_numeric(pred_df["close"], errors="coerce"),
                "window_id": win_id,
                "window_start": window_start,
                "window_end": window_end,
            }
        )
        all_pred_rows.append(win_compare)

    if len(all_pred_rows) == 0:
        raise ValueError("No valid rolling windows generated. Please check date range and pred-len.")

    compare_df = pd.concat(all_pred_rows, axis=0, ignore_index=True)
    compare_df = compare_df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    compare_df = compare_df[(compare_df["date"] >= start_date) & (compare_df["date"] <= end_date)].reset_index(drop=True)

    for _, r in compare_df.iterrows():
        dt = r["date"].to_pydatetime()
        pred_ytm, pred_clean, pred_ai = calculate_ytm_from_t2606_futures(dt, float(r["pred_close"]))
        actual_ytm, actual_clean, actual_ai = calculate_ytm_from_t2606_futures(dt, float(r["actual_close"]))

        rows.append(
            {
                "date": r["date"],
                "actual_close": float(r["actual_close"]),
                "pred_close": float(r["pred_close"]),
                "actual_clean_price": actual_clean,
                "pred_clean_price": pred_clean,
                "actual_ai": actual_ai,
                "pred_ai": pred_ai,
                "actual_implied_ytm_pct": actual_ytm * 100.0 if pd.notna(actual_ytm) else pd.NA,
                "pred_implied_ytm_pct": pred_ytm * 100.0 if pd.notna(pred_ytm) else pd.NA,
            }
        )

    implied_df = pd.DataFrame(rows)
    yield_df = load_10y_yield(yield_xlsx)
    merged_df = implied_df.merge(yield_df, on="date", how="left")
    merged_df["pred_vs_real_yield_error_bp"] = (merged_df["pred_implied_ytm_pct"] - merged_df["yield_10y_real_pct"]) * 100.0
    merged_df["actual_vs_real_yield_error_bp"] = (merged_df["actual_implied_ytm_pct"] - merged_df["yield_10y_real_pct"]) * 100.0

    compare_csv = output_dir / "kronos_rolling_5d_close_compare.csv"
    yield_compare_csv = output_dir / "kronos_rolling_5d_pred_close_to_10y_yield_compare.csv"
    yield_compare_png = output_dir / "kronos_pred_close_to_10y_yield_compare.png"

    compare_df.to_csv(compare_csv, index=False, encoding="utf-8-sig")
    merged_df.to_csv(yield_compare_csv, index=False, encoding="utf-8-sig")
    plot_yield_compare(merged_df=merged_df, output_png=yield_compare_png)

    print("=" * 80)
    print(f"Saved rolling close compare: {compare_csv}")
    print(f"Saved yield compare csv:     {yield_compare_csv}")
    print(f"Saved yield compare png:     {yield_compare_png}")


if __name__ == "__main__":
    main()
