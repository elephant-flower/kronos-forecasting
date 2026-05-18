import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from model import Kronos, KronosPredictor, KronosTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FUTURES_INPUT = PROJECT_ROOT / "十年国债主连.csv"
DEFAULT_YIELD_INPUT = PROJECT_ROOT / "中债国债到期收益率10年.xlsx"
DEFAULT_TARGET_DATE = "2026-03-20"
DEFAULT_LOOKBACK = 64
DEFAULT_PRED_LEN = 1
DEFAULT_MODEL_PATH = PROJECT_ROOT / "Kronos" / "finetune_csv" / "finetuned" / "bond_yield_10y_daily" / "basemodel" / "best_model"
DEFAULT_TOKENIZER_PATH = PROJECT_ROOT / "Kronos" / "finetune_csv" / "finetuned" / "bond_yield_10y_daily" / "tokenizer" / "best_model"
DEFAULT_FIG_PATH = PROJECT_ROOT / "Kronos" / "figures" / "bond_yield_compare_last10_report.png"
DEFAULT_CSV_PATH = PROJECT_ROOT / "Kronos" / "figures" / "bond_yield_compare_last10_report.csv"
DEFAULT_FULL_FIG_PATH = PROJECT_ROOT / "Kronos" / "figures" / "bond_yield_full_actual_with_last10_pred.png"
ACTUAL_COLOR = "blue"
PRED_COLOR = "red"


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    return pd.read_csv(path)


def resolve_column(columns, candidates, role_name):
    for c in candidates:
        if c in columns:
            return c
    raise ValueError(f"Missing {role_name} column. Candidates: {candidates}")


def parse_futures_df(path: Path) -> pd.DataFrame:
    df = load_table(path)
    date_col = resolve_column(df.columns, ["日期", "交易日", "date", "timestamp"], "futures date")
    open_col = resolve_column(df.columns, ["开盘价", "open"], "futures open")
    high_col = resolve_column(df.columns, ["最高价", "high"], "futures high")
    low_col = resolve_column(df.columns, ["最低价", "low"], "futures low")
    close_col = resolve_column(df.columns, ["收盘价", "close"], "futures close")
    volume_col = resolve_column(df.columns, ["成交量", "volume"], "futures volume")

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df[date_col], format="mixed", errors="coerce")
    out["open"] = pd.to_numeric(df[open_col], errors="coerce")
    out["high"] = pd.to_numeric(df[high_col], errors="coerce")
    out["low"] = pd.to_numeric(df[low_col], errors="coerce")
    out["futures_close"] = pd.to_numeric(df[close_col], errors="coerce")
    out["volume"] = pd.to_numeric(df[volume_col], errors="coerce")

    amount_source = None
    for c in ["持仓量", "open_interest", "oi", "成交额", "amount"]:
        if c in df.columns:
            amount_source = pd.to_numeric(df[c], errors="coerce")
            break
    if amount_source is None:
        amount_source = out["volume"] * out["futures_close"]
    out["amount"] = pd.to_numeric(amount_source, errors="coerce")

    out = out.dropna(subset=["date", "open", "high", "low", "futures_close", "volume", "amount"])
    out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return out


def parse_yield_df(path: Path, yield_col: str, date_col: str) -> pd.DataFrame:
    df = load_table(path)
    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df[date_col], format="mixed", errors="coerce")
    out["target_yield"] = pd.to_numeric(df[yield_col], errors="coerce")
    out = out.dropna(subset=["date", "target_yield"])
    out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return out


def make_compare_plot(compare_df: pd.DataFrame, fig_path: Path, title_suffix: str) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 13
    plt.rcParams["legend.fontsize"] = 12
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10

    compare_df = compare_df.sort_values("date").reset_index(drop=True)
    mae_bp = compare_df["error_bp"].abs().mean()

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(8.8, 6.4),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.4], "hspace": 0.08},
        constrained_layout=True,
    )

    ax1.plot(compare_df["date"], compare_df["actual_yield"], label="Ground Truth", color=ACTUAL_COLOR, linewidth=1.8)
    ax1.plot(compare_df["date"], compare_df["pred_yield"], label="Prediction", color=PRED_COLOR, linewidth=1.8)
    ax1.set_title(f"10Y Yield: Ground Truth vs Prediction ({title_suffix})")
    ax1.set_ylabel("10Y Yield (%)")
    ax1.grid(True)
    ax1.legend(loc="lower left")
    ax1.text(
        0.01,
        0.03,
        f"MAE: {mae_bp:.3f} bp",
        transform=ax1.transAxes,
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.75, "edgecolor": "#999"},
    )

    bar_colors = ["#2ca02c" if v >= 0 else "#ff7f0e" for v in compare_df["error_bp"]]
    ax2.bar(compare_df["date"], compare_df["error_bp"], color=bar_colors, width=0.8, alpha=0.85)
    ax2.axhline(0.0, color="#333333", linewidth=1.0)
    ax2.set_ylabel("Error (bp)")
    ax2.set_xlabel("Date")
    ax2.grid(True)

    ax2.tick_params(axis="x", rotation=25)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


def make_full_history_plot(merged: pd.DataFrame, compare_df: pd.DataFrame, fig_path: Path, title_suffix: str, lookback_to_show: int) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 13
    plt.rcParams["legend.fontsize"] = 12
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10

    full_df = merged[["date", "target_yield"]].copy().sort_values("date").reset_index(drop=True)
    compare_df = compare_df.sort_values("date").reset_index(drop=True)
    pred_only = compare_df[["date", "pred_yield"]].copy()

    pred_start = compare_df["date"].min()
    pred_end = compare_df["date"].max()

    # 仅展示“输入lookback段 + 预测段”，避免序列过长难以观察
    hist_before_pred = full_df[full_df["date"] < pred_start]
    if len(hist_before_pred) > 0:
        hist_show = hist_before_pred.iloc[-max(1, lookback_to_show):]
        plot_start = hist_show["date"].iloc[0]
    else:
        plot_start = pred_start

    full_window = full_df[(full_df["date"] >= plot_start) & (full_df["date"] <= pred_end)].copy()
    hist_window = full_window[full_window["date"] < pred_start]

    fig, ax = plt.subplots(1, 1, figsize=(8.8, 6.0), constrained_layout=True)
    ax.plot(full_window["date"], full_window["target_yield"], label="Ground Truth", color=ACTUAL_COLOR, linewidth=1.8)
    ax.plot(pred_only["date"], pred_only["pred_yield"], label="Prediction", color=PRED_COLOR, linewidth=1.8)

    if len(pred_only) > 0:
        ax.axvspan(pred_start, pred_end, color="#d62728", alpha=0.07)

    ax.set_title(f"10Y Yield Trend (Lookback + Forecast Window) ({title_suffix})")
    ax.set_xlabel("Date")
    ax.set_ylabel("10Y Yield (%)")
    ax.grid(True)
    ax.legend(loc="lower left")
    ax.tick_params(axis="x", rotation=20)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


def build_feature_df(hist_slice: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": hist_slice["open"].astype(float),
            "high": hist_slice["high"].astype(float),
            "low": hist_slice["low"].astype(float),
            # close 是收益率目标变量
            "close": hist_slice["target_yield"].astype(float),
            "volume": hist_slice["volume"].astype(float),
            "amount": hist_slice["amount"].astype(float),
        }
    )


def predict_one_window(
    merged: pd.DataFrame,
    target_idx: int,
    lookback: int,
    predictor: KronosPredictor,
    pred_len: int,
    temperature: float,
    top_p: float,
    sample_count: int,
) -> pd.DataFrame:
    end_idx = target_idx + pred_len
    if end_idx > len(merged):
        raise ValueError("Target horizon exceeds available historical data for comparison.")

    hist_slice = merged.iloc[target_idx - lookback:target_idx]
    y_slice = merged.iloc[target_idx:end_idx]

    x_df = build_feature_df(hist_slice)
    x_timestamp = hist_slice["date"].reset_index(drop=True)
    y_timestamp = y_slice["date"].reset_index(drop=True)

    pred_df = predictor.predict(
        df=x_df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=pred_len,
        T=temperature,
        top_p=top_p,
        sample_count=sample_count,
        verbose=False,
    )

    compare_df = pd.DataFrame(
        {
            "date": y_timestamp,
            "actual_yield": y_slice["target_yield"].to_numpy(),
            "pred_yield": pred_df["close"].to_numpy(),
        }
    )
    compare_df["error_bp"] = (compare_df["pred_yield"] - compare_df["actual_yield"]) * 100.0
    compare_df["lookback_used"] = lookback
    return compare_df


def rolling_last_n_compare(
    merged: pd.DataFrame,
    last_n: int,
    lookback: int,
    predictor: KronosPredictor,
    temperature: float,
    top_p: float,
    sample_count: int,
) -> pd.DataFrame:
    last_indices = list(range(max(1, len(merged) - last_n), len(merged)))
    if not last_indices:
        raise ValueError("Insufficient merged data for last-n mode")

    rows = []
    for target_idx in last_indices:
        lookback_used = target_idx if lookback <= 0 else min(lookback, target_idx)
        if lookback_used <= 0:
            continue
        one_df = predict_one_window(
            merged=merged,
            target_idx=target_idx,
            lookback=lookback_used,
            predictor=predictor,
            pred_len=1,
            temperature=temperature,
            top_p=top_p,
            sample_count=sample_count,
        )
        rows.append(one_df)

    if not rows:
        raise ValueError("No valid windows were generated in last-n mode")
    return pd.concat(rows, ignore_index=True).drop_duplicates(subset=["date"], keep="last")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest-style historical date prediction and actual-vs-prediction plot")
    parser.add_argument("--futures-input", default=str(DEFAULT_FUTURES_INPUT), help="Futures feature file path")
    parser.add_argument("--yield-input", default=str(DEFAULT_YIELD_INPUT), help="10Y yield file path")
    parser.add_argument("--yield-column", default="中债国债到期收益率:10年", help="Yield column name")
    parser.add_argument("--yield-date-column", default="指标名称", help="Yield date column name")
    parser.add_argument("--target-date", default=DEFAULT_TARGET_DATE, help="First prediction date, e.g. 2026-03-20")
    parser.add_argument("--mode", choices=["single", "last-n"], default="last-n", help="single: 单个日期；last-n: 最后N个工作日滚动")
    parser.add_argument("--last-n", type=int, default=10, help="mode=last-n 时，滚动预测最后N个工作日")
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK, help="历史窗口长度；传入<=0时自动取可用最大长度")
    parser.add_argument("--pred-len", type=int, default=DEFAULT_PRED_LEN, help="Number of future points to compare")
    parser.add_argument("--max-context", type=int, default=512, help="KronosPredictor max_context")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Fine-tuned model path")
    parser.add_argument("--tokenizer-path", default=str(DEFAULT_TOKENIZER_PATH), help="Fine-tuned tokenizer path")
    parser.add_argument("--sample-count", type=int, default=1, help="Sampling count for Kronos")
    parser.add_argument("--temperature", type=float, default=0.6, help="Temperature for Kronos")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p for Kronos")
    parser.add_argument("--auto-lookback", action="store_true", help="在 last-n 模式自动搜索最优 lookback")
    parser.add_argument("--lookback-candidates", default="16,24,32,48,64,80,96,128,160,192,256,320,512", help="自动搜索候选，逗号分隔")
    parser.add_argument("--output-fig", default=str(DEFAULT_FIG_PATH), help="Output figure path")
    parser.add_argument("--output-csv", default=str(DEFAULT_CSV_PATH), help="Output compare CSV path")
    parser.add_argument("--output-full-fig", default=str(DEFAULT_FULL_FIG_PATH), help="Output full-history figure path")
    args = parser.parse_args()

    futures_df = parse_futures_df(Path(args.futures_input))
    yield_df = parse_yield_df(Path(args.yield_input), args.yield_column, args.yield_date_column)

    merged = futures_df.merge(yield_df, on="date", how="inner")
    merged = merged.sort_values("date").reset_index(drop=True)
    if merged.empty:
        raise ValueError("Merged dataset is empty. Check futures/yield date overlap.")

    target_date = pd.Timestamp(args.target_date)
    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    model = Kronos.from_pretrained(args.model_path, local_files_only=True)
    predictor = KronosPredictor(model, tokenizer, max_context=args.max_context)

    if args.mode == "single":
        if target_date not in set(merged["date"]):
            raise ValueError(f"Target date not found in merged data: {target_date.date()}")
        target_idx = int(merged.index[merged["date"] == target_date][0])
        lookback_used = target_idx if args.lookback <= 0 else min(args.lookback, target_idx)
        if lookback_used <= 0:
            raise ValueError("Not enough history before target date.")

        compare_df = predict_one_window(
            merged=merged,
            target_idx=target_idx,
            lookback=lookback_used,
            predictor=predictor,
            pred_len=args.pred_len,
            temperature=args.temperature,
            top_p=args.top_p,
            sample_count=args.sample_count,
        )
        title_suffix = f"single date {target_date.date()}"
    else:
        if args.last_n <= 0:
            raise ValueError("last-n must be > 0")
        if args.pred_len != 1:
            raise ValueError("mode=last-n 当前仅支持 pred-len=1（滚动单步预测）")

        selected_lookback = args.lookback
        best_df = None
        if args.auto_lookback:
            candidates = []
            for x in args.lookback_candidates.split(","):
                x = x.strip()
                if x:
                    candidates.append(int(x))
            if not candidates:
                raise ValueError("No valid lookback candidates for auto-lookback")

            best_mae = None
            best_lb = None
            for lb in candidates:
                trial_df = rolling_last_n_compare(
                    merged=merged,
                    last_n=args.last_n,
                    lookback=lb,
                    predictor=predictor,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    sample_count=args.sample_count,
                )
                mae = trial_df["error_bp"].abs().mean()
                print(f"Auto-lookback candidate {lb}: MAE={mae:.4f} bp")
                if best_mae is None or mae < best_mae:
                    best_mae = mae
                    best_lb = lb
                    best_df = trial_df.copy()

            selected_lookback = best_lb
            print(f"Auto-lookback selected: {selected_lookback} (MAE={best_mae:.4f} bp)")

        if args.auto_lookback and best_df is not None:
            compare_df = best_df
        else:
            compare_df = rolling_last_n_compare(
                merged=merged,
                last_n=args.last_n,
                lookback=selected_lookback,
                predictor=predictor,
                temperature=args.temperature,
                top_p=args.top_p,
                sample_count=args.sample_count,
            )
        title_suffix = f"last {len(compare_df)} workdays rolling"

    fig_path = Path(args.output_fig)
    csv_path = Path(args.output_csv)
    full_fig_path = Path(args.output_full_fig)
    make_compare_plot(compare_df.sort_values("date").reset_index(drop=True), fig_path, title_suffix)
    lookback_for_plot = int(compare_df["lookback_used"].iloc[-1]) if "lookback_used" in compare_df.columns else max(1, args.lookback)
    make_full_history_plot(merged, compare_df, full_fig_path, title_suffix, lookback_for_plot)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    compare_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    mae_bp = compare_df["error_bp"].abs().mean()
    print(f"Mode: {args.mode}")
    print(f"Rows compared: {len(compare_df)}")
    print(f"Mean abs error: {mae_bp:.4f} bp")
    print(f"Lookback arg: {args.lookback} (<=0 表示每个窗口自动取最大可用历史)")
    if args.mode == "last-n" and args.auto_lookback:
        print(f"Lookback selected by auto-search: {selected_lookback}")
    print(f"Predictor max_context: {args.max_context}")
    print(f"Figure saved: {fig_path}")
    print(f"Full-history figure saved: {full_fig_path}")
    print(f"Compare CSV saved: {csv_path}")
    print(compare_df.to_string(index=False))


if __name__ == "__main__":
    main()
