import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from model import Kronos, KronosPredictor, KronosTokenizer

DEFAULT_INPUT_PATH = WORKSPACE_ROOT / "十年国债主连.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "figures"
DEFAULT_YIELD_PATH = WORKSPACE_ROOT / "中债国债到期收益率10年.xlsx"
FEATURE_COLS = ["open", "high", "low", "close", "volume", "amount"]
METRIC_COLS = ["open", "high", "low", "close", "volume"]


def resolve_column(columns, candidates, role_name):
    for c in candidates:
        if c in columns:
            return c
    raise ValueError(f"Missing {role_name} column. Candidates: {candidates}")


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def parse_date(series: pd.Series) -> pd.Series:
    as_text = series.astype(str).str.strip()
    if as_text.str.fullmatch(r"\d{8}").all():
        return pd.to_datetime(as_text, format="%Y%m%d", errors="coerce")
    return pd.to_datetime(series, errors="coerce")


def load_kline_input(path: Path) -> pd.DataFrame:
    raw = load_table(path)

    date_col = resolve_column(raw.columns, ["日期", "交易日", "date", "timestamp", "timestamps"], "date")
    open_col = resolve_column(raw.columns, ["开盘价", "open"], "open")
    high_col = resolve_column(raw.columns, ["最高价", "high"], "high")
    low_col = resolve_column(raw.columns, ["最低价", "low"], "low")
    close_col = resolve_column(raw.columns, ["收盘价", "close"], "close")
    volume_col = resolve_column(raw.columns, ["成交量", "volume"], "volume")

    df = pd.DataFrame()
    df["timestamps"] = parse_date(raw[date_col])
    df["open"] = pd.to_numeric(raw[open_col], errors="coerce")
    df["high"] = pd.to_numeric(raw[high_col], errors="coerce")
    df["low"] = pd.to_numeric(raw[low_col], errors="coerce")
    df["close"] = pd.to_numeric(raw[close_col], errors="coerce")
    df["volume"] = pd.to_numeric(raw[volume_col], errors="coerce")

    amount_src = None
    for c in ["成交额", "amount", "持仓量", "open_interest", "oi"]:
        if c in raw.columns:
            amount_src = pd.to_numeric(raw[c], errors="coerce")
            break
    if amount_src is None:
        amount_src = df["close"] * df["volume"]
    df["amount"] = pd.to_numeric(amount_src, errors="coerce")

    df = df.dropna(subset=["timestamps", *FEATURE_COLS])
    df = df.sort_values("timestamps").drop_duplicates(subset=["timestamps"], keep="last").reset_index(drop=True)

    if len(df) < 2:
        raise ValueError("Input data is too short after cleaning.")

    return df


def parse_lookback_grid(grid_text: str) -> List[int]:
    if not grid_text.strip():
        return []
    vals = []
    for x in grid_text.split(","):
        v = int(x.strip())
        if v > 1:
            vals.append(v)
    return sorted(set(vals))


def normalize_pred_df(pred_df: pd.DataFrame, y_timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    out = pred_df.copy().reset_index(drop=True)
    out["timestamps"] = pd.to_datetime(y_timestamps)

    for c in FEATURE_COLS:
        if c not in out.columns:
            out[c] = 0.0
        out[c] = pd.to_numeric(out[c], errors="coerce")

    return out[["timestamps", *FEATURE_COLS]]


def calc_metrics(actual_df: pd.DataFrame, pred_df: pd.DataFrame, columns: List[str]) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    for c in columns:
        y_true = pd.to_numeric(actual_df[c], errors="coerce").to_numpy(dtype=np.float64)
        y_pred = pd.to_numeric(pred_df[c], errors="coerce").to_numpy(dtype=np.float64)
        valid = ~(np.isnan(y_true) | np.isnan(y_pred))
        if valid.sum() == 0:
            metrics[f"{c}_mse"] = np.nan
            metrics[f"{c}_mae"] = np.nan
            metrics[f"{c}_rmse"] = np.nan
            continue
        err = y_pred[valid] - y_true[valid]
        mse = float(np.mean(err ** 2))
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(mse))
        metrics[f"{c}_mse"] = mse
        metrics[f"{c}_mae"] = mae
        metrics[f"{c}_rmse"] = rmse

    metrics["overall_mse_mean"] = float(np.nanmean([metrics[f"{c}_mse"] for c in columns]))
    metrics["overall_mae_mean"] = float(np.nanmean([metrics[f"{c}_mae"] for c in columns]))
    metrics["overall_rmse_mean"] = float(np.nanmean([metrics[f"{c}_rmse"] for c in columns]))
    return metrics


def make_prediction_window(
    predictor: KronosPredictor,
    kline_df: pd.DataFrame,
    split_idx: int,
    lookback: int,
    pred_len: int,
    temperature: float,
    top_p: float,
    sample_count: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    x_df = kline_df.iloc[split_idx - lookback:split_idx].reset_index(drop=True)
    x_timestamp = x_df["timestamps"]
    actual_df = kline_df.iloc[split_idx:split_idx + pred_len].reset_index(drop=True)
    y_timestamp = pd.DatetimeIndex(actual_df["timestamps"]) 

    pred_raw = predictor.predict(
        df=x_df[FEATURE_COLS],
        x_timestamp=x_timestamp,
        y_timestamp=pd.Series(y_timestamp),
        pred_len=pred_len,
        T=temperature,
        top_p=top_p,
        sample_count=sample_count,
        verbose=False,
    )
    pred_df = normalize_pred_df(pred_raw, y_timestamp)
    return actual_df, pred_df


def run_rolling_backtest(
    predictor: KronosPredictor,
    kline_df: pd.DataFrame,
    lookback: int,
    pred_len: int,
    rolling_windows: int,
    rolling_step: int,
    temperature: float,
    top_p: float,
    sample_count: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    max_split = len(kline_df) - pred_len
    split_list = list(range(lookback, max_split + 1, max(1, rolling_step)))
    if len(split_list) == 0:
        raise ValueError("No valid split index for rolling backtest. Please reduce lookback or pred-len.")
    split_list = split_list[-rolling_windows:]

    metrics_rows = []
    detail_frames = []

    for i, split_idx in enumerate(split_list, start=1):
        actual_df, pred_df = make_prediction_window(
            predictor=predictor,
            kline_df=kline_df,
            split_idx=split_idx,
            lookback=lookback,
            pred_len=pred_len,
            temperature=temperature,
            top_p=top_p,
            sample_count=sample_count,
        )

        row = {
            "window_id": i,
            "split_idx": split_idx,
            "start_date": actual_df["timestamps"].iloc[0].strftime("%Y-%m-%d"),
            "end_date": actual_df["timestamps"].iloc[-1].strftime("%Y-%m-%d"),
            "lookback": lookback,
            "pred_len": pred_len,
        }
        row.update(calc_metrics(actual_df, pred_df, METRIC_COLS))
        metrics_rows.append(row)

        detail = actual_df[["timestamps", *FEATURE_COLS]].copy()
        detail = detail.rename(columns={c: f"actual_{c}" for c in FEATURE_COLS})
        pred_part = pred_df[["timestamps", *FEATURE_COLS]].copy().rename(columns={c: f"pred_{c}" for c in FEATURE_COLS})
        detail = detail.merge(pred_part, on="timestamps", how="left")
        detail["window_id"] = i
        detail_frames.append(detail)

    metrics_df = pd.DataFrame(metrics_rows)
    summary = {"window_id": "avg", "split_idx": -1, "start_date": "-", "end_date": "-", "lookback": lookback, "pred_len": pred_len}
    for c in metrics_df.columns:
        if c in summary:
            continue
        if pd.api.types.is_numeric_dtype(metrics_df[c]):
            summary[c] = float(metrics_df[c].mean())
    metrics_df = pd.concat([metrics_df, pd.DataFrame([summary])], ignore_index=True)

    detail_df = pd.concat(detail_frames, axis=0, ignore_index=True)
    return metrics_df, detail_df


def evaluate_lookback_grid(
    predictor: KronosPredictor,
    kline_df: pd.DataFrame,
    lookbacks: List[int],
    pred_len: int,
    rolling_windows: int,
    rolling_step: int,
    temperature: float,
    top_p: float,
    sample_count: int,
) -> pd.DataFrame:
    rows = []
    for lb in lookbacks:
        if lb + pred_len > len(kline_df):
            continue
        metrics_df, _ = run_rolling_backtest(
            predictor=predictor,
            kline_df=kline_df,
            lookback=lb,
            pred_len=pred_len,
            rolling_windows=rolling_windows,
            rolling_step=rolling_step,
            temperature=temperature,
            top_p=top_p,
            sample_count=sample_count,
        )
        avg_row = metrics_df.iloc[-1].to_dict()
        rows.append(
            {
                "lookback": lb,
                "close_mse": avg_row.get("close_mse", np.nan),
                "close_rmse": avg_row.get("close_rmse", np.nan),
                "close_mae": avg_row.get("close_mae", np.nan),
                "overall_mse_mean": avg_row.get("overall_mse_mean", np.nan),
                "overall_rmse_mean": avg_row.get("overall_rmse_mean", np.nan),
                "overall_mae_mean": avg_row.get("overall_mae_mean", np.nan),
            }
        )

    out = pd.DataFrame(rows)
    if len(out) == 0:
        raise ValueError("Lookback scan produced empty results. Check lookback-grid and data length.")
    out = out.sort_values("close_mse", ascending=True).reset_index(drop=True)
    out["rank_by_close_mse"] = np.arange(1, len(out) + 1)
    return out


def draw_candles(ax, df: pd.DataFrame, x_offset: int, up_color: str, down_color: str, body_width: float = 0.62):
    x_vals = np.arange(len(df)) + x_offset
    for i, (_, row) in enumerate(df.iterrows()):
        x = x_vals[i]
        o = float(row["open"])
        h = float(row["high"])
        l = float(row["low"])
        c = float(row["close"])

        if np.isnan([o, h, l, c]).any():
            continue

        color = up_color if c >= o else down_color
        ax.vlines(x, l, h, color=color, linewidth=1.1, alpha=0.95)

        body_bottom = min(o, c)
        body_height = max(abs(c - o), 1e-8)
        rect = Rectangle(
            (x - body_width / 2.0, body_bottom),
            body_width,
            body_height,
            facecolor=color,
            edgecolor=color,
            linewidth=1.0,
            alpha=0.85,
        )
        ax.add_patch(rect)


def draw_volume_bars(ax, df: pd.DataFrame, x_offset: int, width: float, alpha: float, label_prefix: str):
    x_vals = np.arange(len(df)) + x_offset
    vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    is_up = (pd.to_numeric(df["close"], errors="coerce") >= pd.to_numeric(df["open"], errors="coerce")).to_numpy()
    colors = np.where(is_up, "#2A9D8F", "#E76F51")
    ax.bar(x_vals, vol, width=width, color=colors, alpha=alpha, edgecolor=colors, label=label_prefix)


def plot_history_and_prediction(
    history_df: pd.DataFrame,
    actual_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    output_png: Path,
):
    fig, (ax_price, ax_vol) = plt.subplots(
        2,
        1,
        figsize=(14, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.2]},
    )

    draw_candles(ax_price, history_df, x_offset=0, up_color="#2A9D8F", down_color="#1D3557")
    target_start = len(history_df) - len(actual_df)
    draw_candles(ax_price, pred_df, x_offset=target_start, up_color="#F4A261", down_color="#E76F51")

    split_x = target_start - 0.5
    ax_price.axvline(split_x, color="#6C757D", linestyle="--", linewidth=1.2, alpha=0.8)

    x_target = np.arange(target_start, len(history_df))
    ax_price.plot(x_target, actual_df["close"].to_numpy(), color="#1D3557", linewidth=1.8, label="Actual close")
    ax_price.plot(x_target, pred_df["close"].to_numpy(), color="#E76F51", linewidth=1.8, linestyle="--", label="Pred close")

    ax_price.set_title("Kronos 5D Backtest: Last Window Candles + Volume")
    ax_price.set_ylabel("Price")
    ax_price.grid(True, alpha=0.22)

    hist_patch = Rectangle((0, 0), 1, 1, facecolor="#2A9D8F", edgecolor="#2A9D8F", alpha=0.85)
    pred_patch = Rectangle((0, 0), 1, 1, facecolor="#F4A261", edgecolor="#F4A261", alpha=0.85)
    handles, labels = ax_price.get_legend_handles_labels()
    ax_price.legend(
        [hist_patch, pred_patch] + handles,
        ["Original candles", "Predicted candles"] + labels,
        loc="upper left",
    )

    # Volume subplot in standard K-line bottom style: bars aligned by time, with up/down colors.
    draw_volume_bars(ax_vol, history_df, x_offset=0, width=0.72, alpha=0.35, label_prefix="Actual volume")
    draw_volume_bars(ax_vol, pred_df, x_offset=target_start, width=0.42, alpha=0.9, label_prefix="Pred volume")
    ax_vol.axvline(split_x, color="#6C757D", linestyle="--", linewidth=1.0, alpha=0.8)
    ax_vol.set_ylabel("Volume")
    ax_vol.set_xlabel("Date")
    ax_vol.grid(True, alpha=0.15)
    ax_vol.legend(loc="upper left")

    tick_count = min(10, len(history_df))
    tick_idx = np.linspace(0, len(history_df) - 1, tick_count, dtype=int)
    tick_labels = history_df.loc[tick_idx, "timestamps"].dt.strftime("%Y-%m-%d").tolist()
    ax_vol.set_xticks(tick_idx)
    ax_vol.set_xticklabels(tick_labels, rotation=35, ha="right")

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=160)
    plt.close(fig)


def generate_mc_paths(
    predictor: KronosPredictor,
    x_df: pd.DataFrame,
    y_timestamp: pd.DatetimeIndex,
    pred_len: int,
    temperature: float,
    top_p: float,
    mc_paths: int,
) -> np.ndarray:
    all_paths = []
    for _ in range(mc_paths):
        pred_raw = predictor.predict(
            df=x_df[FEATURE_COLS],
            x_timestamp=x_df["timestamps"],
            y_timestamp=pd.Series(y_timestamp),
            pred_len=pred_len,
            T=temperature,
            top_p=top_p,
            sample_count=1,
            verbose=False,
        )
        pred_df = normalize_pred_df(pred_raw, y_timestamp)
        all_paths.append(pred_df[FEATURE_COLS].to_numpy(dtype=np.float64))
    # Shape: (mc_paths, pred_len, n_features)
    return np.stack(all_paths, axis=0)


def summarize_mc_paths(mc_paths_arr: np.ndarray, y_timestamp: pd.DatetimeIndex) -> pd.DataFrame:
    feat_idx = {c: i for i, c in enumerate(FEATURE_COLS)}
    out = pd.DataFrame({"timestamps": pd.to_datetime(y_timestamp)})

    for c in ["open", "close", "volume"]:
        arr = mc_paths_arr[:, :, feat_idx[c]]
        out[f"{c}_mean"] = arr.mean(axis=0)
        out[f"{c}_min"] = arr.min(axis=0)
        out[f"{c}_max"] = arr.max(axis=0)

    return out


def plot_probabilistic_single_price_volume(
    history_df: pd.DataFrame,
    actual_target_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    price_col: str,
    title: str,
    output_png: Path,
):
    fig, (ax_price, ax_vol) = plt.subplots(
        2,
        1,
        figsize=(14, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.2]},
    )

    full_hist_df = pd.concat([history_df, actual_target_df], axis=0, ignore_index=True)
    full_hist_df = full_hist_df.sort_values("timestamps").drop_duplicates(subset=["timestamps"], keep="last")

    x_hist = pd.to_datetime(full_hist_df["timestamps"])
    x_pred = pd.to_datetime(summary_df["timestamps"])

    hist_label = "Historical Open" if price_col == "open" else "Historical Close"
    mean_color = "#FF9E3D" if price_col == "open" else "#E76F51"
    range_color = "#FFCF99" if price_col == "open" else "#F8B4A8"

    if price_col == "open":
        # Open forecast chart: only show open-related historical line, with a darker color for readability.
        ax_price.plot(x_hist, full_hist_df["open"], color="#1E4FA3", linewidth=1.9, label=hist_label)
    else:
        # Close forecast chart keeps continuous historical close for direct comparison.
        ax_price.plot(x_hist, full_hist_df["close"], color="#5A84E8", linewidth=1.8, label="Historical Close (Continuous)")
    ax_price.plot(x_pred, summary_df[f"{price_col}_mean"], color=mean_color, linewidth=2.0, label=f"Forecast {price_col.capitalize()} Mean")

    ax_price.fill_between(
        x_pred,
        summary_df[f"{price_col}_min"],
        summary_df[f"{price_col}_max"],
        color=range_color,
        alpha=0.35,
        label=f"{price_col.capitalize()} Forecast Range (Min-Max)",
    )

    split_time = x_pred.iloc[0]
    ax_price.axvline(split_time, color="#E63946", linestyle="--", linewidth=1.3, alpha=0.85)

    ax_price.set_title(title)
    ax_price.set_ylabel("Price")
    ax_price.grid(True, alpha=0.22)
    ax_price.legend(loc="upper left")

    # Bottom subplot: standard volume bars for historical and mean forecast volume.
    hist_up = full_hist_df["close"].to_numpy() >= full_hist_df["open"].to_numpy()
    hist_colors = np.where(hist_up, "#7BC8F6", "#4EA8DE")
    ax_vol.bar(x_hist, full_hist_df["volume"], width=0.8, color=hist_colors, alpha=0.65, label="Historical Volume")

    pred_up = summary_df["close_mean"].to_numpy() >= summary_df["open_mean"].to_numpy()
    pred_colors = np.where(pred_up, "#F4A261", "#E76F51")
    ax_vol.bar(x_pred, summary_df["volume_mean"], width=0.6, color=pred_colors, alpha=0.9, label="Mean Forecasted Volume")

    ax_vol.fill_between(
        x_pred,
        summary_df["volume_min"],
        summary_df["volume_max"],
        color="#FAD7A0",
        alpha=0.25,
        label="Volume Forecast Range (Min-Max)",
    )

    ax_vol.axvline(split_time, color="#E63946", linestyle="--", linewidth=1.2, alpha=0.85)
    ax_vol.set_ylabel("Volume")
    ax_vol.set_xlabel("Time")
    ax_vol.grid(True, alpha=0.16)
    ax_vol.legend(loc="upper left")

    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=160)
    plt.close(fig)


def plot_open_close_error_dual_axis(compare_df: pd.DataFrame, output_png: Path):
    ts = pd.to_datetime(compare_df["timestamps"])
    open_diff = pd.to_numeric(compare_df["open_diff"], errors="coerce")
    close_diff = pd.to_numeric(compare_df["close_diff"], errors="coerce")

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax2 = ax1.twinx()

    ax1.plot(ts, open_diff, color="#F4A261", linewidth=2.0, marker="o", label="Open Diff (Pred-Actual)")
    ax2.plot(ts, close_diff, color="#E76F51", linewidth=2.0, marker="s", linestyle="--", label="Close Diff (Pred-Actual)")

    ax1.axhline(0, color="#6C757D", linestyle=":", linewidth=1.2)

    ax1.set_title("Open/Close Prediction Error (Dual Axis)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Open Diff", color="#F4A261")
    ax2.set_ylabel("Close Diff", color="#E76F51")
    ax1.grid(True, alpha=0.2)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left")

    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=160)
    plt.close(fig)


def fit_close_to_yield_mapping(kline_df: pd.DataFrame, yield_path: Path, yield_col: str, yield_date_col: str):
    ydf = load_table(yield_path)

    y_date_col = yield_date_col or resolve_column(ydf.columns, ["日期", "交易日", "date", "timestamp", "指标名称"], "yield date")
    y_value_col = yield_col or resolve_column(ydf.columns, ["中债国债到期收益率:10年", "十年期国债收益率", "yield", "close"], "yield value")

    y = pd.DataFrame()
    y["timestamps"] = pd.to_datetime(ydf[y_date_col], format="mixed", errors="coerce")
    y["yield"] = pd.to_numeric(ydf[y_value_col], errors="coerce")
    y = y.dropna().sort_values("timestamps").drop_duplicates(subset=["timestamps"], keep="last")

    merged = kline_df[["timestamps", "close"]].merge(y, on="timestamps", how="inner")
    if len(merged) < 20:
        raise ValueError("Too few overlap points (<20) to fit close-to-yield mapping.")

    x = merged["close"].to_numpy(dtype=np.float64)
    yy = merged["yield"].to_numpy(dtype=np.float64)
    slope, intercept = np.polyfit(x, yy, 1)
    return float(slope), float(intercept), len(merged)


def main():
    parser = argparse.ArgumentParser(
        description="Kronos 5D backtest, lookback scan, rolling forecast metrics, and K-line+volume visualization."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Input CSV/XLSX with OHLCV")
    parser.add_argument("--tokenizer", default="NeoQuasar/Kronos-Tokenizer-2k", help="Tokenizer path or HF id")
    parser.add_argument("--model", default="NeoQuasar/Kronos-mini", help="Model path or HF id")
    parser.add_argument("--lookback", type=int, default=64, help="Lookback window (used when scan is off)")
    parser.add_argument("--pred-len", type=int, default=10, help="Prediction length for each backtest window")
    parser.add_argument("--max-context", type=int, default=512, help="Kronos predictor max context")
    parser.add_argument("--history-plot-days", type=int, default=60, help="How many historical days to display")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.9, help="Sampling top-p")
    parser.add_argument("--sample-count", type=int, default=1, help="Sampling paths to average")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory")

    parser.add_argument("--mc-paths", type=int, default=30, help="Monte Carlo path count for probabilistic chart")
    parser.add_argument("--prob-history-days", type=int, default=120, help="Historical points to display in probabilistic chart")
    parser.add_argument("--skip-prob-chart", action="store_true", help="Skip generating additional probabilistic open/close range chart")

    parser.add_argument("--run-lookback-scan", action="store_true", help="Scan lookback grid and rank by close MSE")
    parser.add_argument("--lookback-grid", default="32,48,64,80,96,128,160", help="Comma-separated lookback candidates")
    parser.add_argument("--use-best-lookback", action="store_true", help="When scanning, use best lookback for final plotting and rolling")

    parser.add_argument("--run-rolling", action="store_true", help="Run rolling forecast evaluation with selected lookback")
    parser.add_argument("--rolling-windows", type=int, default=12, help="How many recent rolling windows to evaluate")
    parser.add_argument("--rolling-step", type=int, default=1, help="Step between rolling windows")

    parser.add_argument("--yield-input", default="", help="Optional yield file path for close->yield mapping")
    parser.add_argument("--yield-column", default="中债国债到期收益率:10年", help="Yield value column")
    parser.add_argument("--yield-date-column", default="指标名称", help="Yield date column")

    args = parser.parse_args()

    in_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    kline_df = load_kline_input(in_path)
    if args.pred_len <= 0:
        raise ValueError("pred-len must be > 0")

    print(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer)
    print(f"Loading model: {args.model}")
    model = Kronos.from_pretrained(args.model)
    predictor = KronosPredictor(model, tokenizer, max_context=args.max_context)

    selected_lookback = args.lookback

    if args.run_lookback_scan:
        lookbacks = parse_lookback_grid(args.lookback_grid)
        scan_df = evaluate_lookback_grid(
            predictor=predictor,
            kline_df=kline_df,
            lookbacks=lookbacks,
            pred_len=args.pred_len,
            rolling_windows=args.rolling_windows,
            rolling_step=args.rolling_step,
            temperature=args.temperature,
            top_p=args.top_p,
            sample_count=args.sample_count,
        )
        scan_csv = output_dir / "kronos_lookback_scan_summary.csv"
        scan_df.to_csv(scan_csv, index=False, encoding="utf-8-sig")
        print(f"Saved lookback scan summary: {scan_csv}")
        print("Top lookback candidates by close_mse:")
        print(scan_df[["lookback", "close_mse", "close_rmse", "overall_mse_mean"]].head(5).to_string(index=False))

        if args.use_best_lookback:
            selected_lookback = int(scan_df.iloc[0]["lookback"])
            print(f"Selected lookback from scan: {selected_lookback}")

    min_required = selected_lookback + args.pred_len
    if len(kline_df) < min_required:
        raise ValueError(
            f"Data length={len(kline_df)} is smaller than selected lookback+pred_len={min_required}"
        )

    split_idx = len(kline_df) - args.pred_len
    actual_target_df, pred_df = make_prediction_window(
        predictor=predictor,
        kline_df=kline_df,
        split_idx=split_idx,
        lookback=selected_lookback,
        pred_len=args.pred_len,
        temperature=args.temperature,
        top_p=args.top_p,
        sample_count=args.sample_count,
    )

    history_plot_days = max(args.history_plot_days, selected_lookback)
    plot_window = min(len(kline_df), history_plot_days + args.pred_len)
    history_plot_df = kline_df.tail(plot_window).reset_index(drop=True)
    actual_plot_df = history_plot_df.tail(args.pred_len).reset_index(drop=True)

    pred_csv = output_dir / "kronos_original_5d_pred_last10.csv"
    compare_csv = output_dir / "kronos_original_5d_last10_compare.csv"
    combined_csv = output_dir / "kronos_original_5d_history_vs_pred10_for_plot.csv"
    chart_png = output_dir / "kronos_original_5d_history_vs_pred10_kline.png"

    pred_df.to_csv(pred_csv, index=False, encoding="utf-8-sig")

    history_tagged = history_plot_df.copy()
    history_tagged["segment"] = "original"
    pred_tagged = pred_df.copy()
    pred_tagged["segment"] = "prediction"
    pd.concat([history_tagged, pred_tagged], axis=0, ignore_index=True).to_csv(combined_csv, index=False, encoding="utf-8-sig")

    compare_df = actual_target_df[["timestamps", *FEATURE_COLS]].copy().rename(columns={c: f"actual_{c}" for c in FEATURE_COLS})
    pred_part = pred_df[["timestamps", *FEATURE_COLS]].copy().rename(columns={c: f"pred_{c}" for c in FEATURE_COLS})
    compare_df = compare_df.merge(pred_part, on="timestamps", how="left")
    base_metrics = calc_metrics(
        actual_df=actual_target_df,
        pred_df=pred_df,
        columns=METRIC_COLS,
    )
    for k, v in base_metrics.items():
        compare_df[k] = v
    compare_df.to_csv(compare_csv, index=False, encoding="utf-8-sig")

    plot_history_and_prediction(history_plot_df, actual_plot_df, pred_df, chart_png)

    print(f"Selected lookback:      {selected_lookback}")
    print(f"Saved prediction csv:   {pred_csv}")
    print(f"Saved compare csv:      {compare_csv}")
    print(f"Saved plotting csv:     {combined_csv}")
    print(f"Saved chart png:        {chart_png}")

    if not args.skip_prob_chart:
        prob_history_days = max(args.prob_history_days, selected_lookback)
        history_prob_df = kline_df.iloc[max(0, split_idx - prob_history_days):split_idx].reset_index(drop=True)
        y_timestamp = pd.DatetimeIndex(actual_target_df["timestamps"])
        x_df_for_prob = kline_df.iloc[split_idx - selected_lookback:split_idx].reset_index(drop=True)

        mc_paths_arr = generate_mc_paths(
            predictor=predictor,
            x_df=x_df_for_prob,
            y_timestamp=y_timestamp,
            pred_len=args.pred_len,
            temperature=args.temperature,
            top_p=args.top_p,
            mc_paths=args.mc_paths,
        )
        prob_summary_df = summarize_mc_paths(mc_paths_arr, y_timestamp)

        prob_open_chart_png = output_dir / "kronos_probabilistic_open_volume_forecast.png"
        prob_close_chart_png = output_dir / "kronos_probabilistic_close_volume_forecast.png"
        prob_summary_csv = output_dir / "kronos_probabilistic_summary.csv"
        prob_paths_npz = output_dir / "kronos_probabilistic_paths.npz"

        prob_summary_df.to_csv(prob_summary_csv, index=False, encoding="utf-8-sig")
        np.savez_compressed(
            prob_paths_npz,
            timestamps=np.array(y_timestamp.astype(str)),
            features=np.array(FEATURE_COLS),
            paths=mc_paths_arr,
        )
        plot_probabilistic_single_price_volume(
            history_df=history_prob_df,
            actual_target_df=actual_target_df,
            summary_df=prob_summary_df,
            price_col="open",
            title="10Y Treasury Futures Probabilistic OPEN Forecast",
            output_png=prob_open_chart_png,
        )
        plot_probabilistic_single_price_volume(
            history_df=history_prob_df,
            actual_target_df=actual_target_df,
            summary_df=prob_summary_df,
            price_col="close",
            title="10Y Treasury Futures Probabilistic CLOSE Forecast",
            output_png=prob_close_chart_png,
        )
        print(f"Saved probabilistic open chart:  {prob_open_chart_png}")
        print(f"Saved probabilistic close chart: {prob_close_chart_png}")
        print(f"Saved probabilistic csv:   {prob_summary_csv}")
        print(f"Saved probabilistic npz:   {prob_paths_npz}")

        oc_compare_csv = output_dir / "kronos_last10_open_close_compare.csv"
        oc_compare = pd.DataFrame({
            "timestamps": actual_target_df["timestamps"],
            "actual_open": actual_target_df["open"],
            "pred_open": pred_df["open"],
            "open_diff": pred_df["open"] - actual_target_df["open"],
            "actual_close": actual_target_df["close"],
            "pred_close": pred_df["close"],
            "close_diff": pred_df["close"] - actual_target_df["close"],
        })
        oc_compare.to_csv(oc_compare_csv, index=False, encoding="utf-8-sig")
        print(f"Saved last10 open/close compare csv: {oc_compare_csv}")

        oc_error_png = output_dir / "kronos_last10_open_close_error_dual_axis.png"
        plot_open_close_error_dual_axis(oc_compare, oc_error_png)
        print(f"Saved open/close error chart: {oc_error_png}")

    if args.run_rolling:
        rolling_metrics_df, rolling_detail_df = run_rolling_backtest(
            predictor=predictor,
            kline_df=kline_df,
            lookback=selected_lookback,
            pred_len=args.pred_len,
            rolling_windows=args.rolling_windows,
            rolling_step=args.rolling_step,
            temperature=args.temperature,
            top_p=args.top_p,
            sample_count=args.sample_count,
        )
        rolling_metrics_csv = output_dir / "kronos_rolling_metrics.csv"
        rolling_detail_csv = output_dir / "kronos_rolling_detail.csv"
        rolling_metrics_df.to_csv(rolling_metrics_csv, index=False, encoding="utf-8-sig")
        rolling_detail_df.to_csv(rolling_detail_csv, index=False, encoding="utf-8-sig")
        print(f"Saved rolling metrics:  {rolling_metrics_csv}")
        print(f"Saved rolling detail:   {rolling_detail_csv}")
        print("Rolling avg metrics:")
        print(rolling_metrics_df.tail(1).to_string(index=False))

    yield_input = args.yield_input.strip()
    if not yield_input and DEFAULT_YIELD_PATH.exists():
        yield_input = str(DEFAULT_YIELD_PATH)

    if yield_input:
        y_path = Path(yield_input)
        if y_path.exists():
            slope, intercept, overlap = fit_close_to_yield_mapping(kline_df, y_path, args.yield_column, args.yield_date_column)
            pred_yield_df = pred_df[["timestamps", "close"]].copy()
            pred_yield_df.rename(columns={"close": "pred_futures_close"}, inplace=True)
            pred_yield_df["pred_10y_yield"] = pred_yield_df["pred_futures_close"] * slope + intercept
            pred_yield_csv = output_dir / "kronos_original_5d_pred10_converted_yield.csv"
            pred_yield_df.to_csv(pred_yield_csv, index=False, encoding="utf-8-sig")
            print(
                "Saved converted yield: "
                f"{pred_yield_csv} (yield = {slope:.8f} * close + {intercept:.8f}, overlap={overlap})"
            )
        else:
            print(f"Skip yield conversion because file does not exist: {y_path}")


if __name__ == "__main__":
    main()
