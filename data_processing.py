import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

# 使用当前仓库代码而不是 PyPI 上同名的 kronos 包
from model import Kronos, KronosTokenizer, KronosPredictor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FUTURES_INPUT = PROJECT_ROOT / "十年国债主连.csv"
DEFAULT_YIELD_INPUT = PROJECT_ROOT / "中债国债到期收益率10年.xlsx"
DEFAULT_OUTPUT = PROJECT_ROOT / "十年国债收益率_预测结果.csv"

# 首次运行建议使用 small，下载体积和推理开销都更低；跑通后可改回 Kronos-base
MODEL_NAME = "NeoQuasar/Kronos-small"
TOKENIZER_NAME = "NeoQuasar/Kronos-Tokenizer-base"
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "")
LOCAL_FILES_ONLY = False
LOOKBACK = 256
PREDICT_HORIZON = 10
TEMPERATURE = 0.6
TOP_P = 0.9
N_SAMPLES = 10


def resolve_col(df: pd.DataFrame, candidates: list[str], role_name: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"缺少{role_name}列，候选列名: {candidates}")


def parse_date_series(raw: pd.Series, role_name: str) -> pd.Series:
    raw = raw.astype(str).str.strip()
    if raw.str.fullmatch(r"\d{8}").all():
        parsed = pd.to_datetime(raw, format="%Y%m%d", errors="coerce")
    else:
        parsed = pd.to_datetime(raw, errors="coerce")
    if parsed.isna().any():
        bad_count = int(parsed.isna().sum())
        raise ValueError(f"{role_name}无法解析为日期，坏值数量: {bad_count}")
    return parsed


def build_future_trading_days(last_date: pd.Timestamp, horizon: int) -> pd.Series:
    return pd.Series(pd.bdate_range(start=last_date + BDay(1), periods=horizon))


def load_table_auto(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    return pd.read_csv(path)


def load_yield_series(yield_path: Path, yield_col_name: str | None, yield_date_col_name: str | None) -> pd.DataFrame:
    if not yield_path.exists():
        raise FileNotFoundError(f"收益率数据文件不存在: {yield_path}")

    ydf = load_table_auto(yield_path)
    date_col = yield_date_col_name or resolve_col(ydf, ["日期", "交易日", "date", "timestamp"], "收益率日期")
    yield_col = yield_col_name or resolve_col(
        ydf,
        ["中债国债到期收益率:10年", "十年期国债收益率", "国债收益率", "yield", "yield_10y", "close"],
        "收益率目标",
    )

    out = pd.DataFrame()
    date_series = pd.to_datetime(ydf[date_col], format="mixed", errors="coerce")
    out["date"] = date_series
    out["target_yield"] = pd.to_numeric(ydf[yield_col], errors="coerce")
    # 过滤中债Excel头部元数据行（如“频率/单位”）和无法解析日期的行
    out = out.dropna(subset=["date", "target_yield"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")

    if out.empty:
        raise ValueError("收益率数据为空：日期或目标列解析后没有有效行。")
    return out.reset_index(drop=True)


def build_model_input(futures_df: pd.DataFrame, yield_df: pd.DataFrame) -> pd.DataFrame:
    merged = futures_df.merge(yield_df, on="date", how="inner")
    if merged.empty:
        raise ValueError("期货数据与收益率数据按日期并表后为空，请检查日期范围和交易日对齐。")

    amount_col = None
    for c in ["持仓量", "open_interest", "oi", "成交额", "amount"]:
        if c in merged.columns:
            amount_col = c
            break

    amount_values = (
        pd.to_numeric(merged[amount_col], errors="coerce")
        if amount_col is not None
        else pd.to_numeric(merged["成交量"], errors="coerce") * pd.to_numeric(merged["收盘价"], errors="coerce")
    )

    kline_df = pd.DataFrame(
        {
            "open": pd.to_numeric(merged["开盘价"], errors="coerce").astype(np.float32),
            "high": pd.to_numeric(merged["最高价"], errors="coerce").astype(np.float32),
            "low": pd.to_numeric(merged["最低价"], errors="coerce").astype(np.float32),
            # 关键改动：close 作为目标变量，直接放十年期国债收益率
            "close": pd.to_numeric(merged["target_yield"], errors="coerce").astype(np.float32),
            "volume": pd.to_numeric(merged["成交量"], errors="coerce").astype(np.float32),
            # amount 放成交额或持仓量，保留多维输入信息
            "amount": pd.to_numeric(amount_values, errors="coerce").astype(np.float32),
        }
    )

    merged = merged.reset_index(drop=True)
    merged["date"] = pd.to_datetime(merged["date"])

    if kline_df.isna().any().any():
        na_count = int(kline_df.isna().sum().sum())
        raise ValueError(f"输入特征/目标存在缺失或非法值，缺失数量: {na_count}")

    return pd.concat([merged[["date"]], kline_df], axis=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用期货多维输入，直接预测十年期国债收益率")
    parser.add_argument("--futures-input", default=str(DEFAULT_FUTURES_INPUT), help="期货多维特征CSV（含日期、OHLC、成交量）")
    parser.add_argument("--yield-input", default=str(DEFAULT_YIELD_INPUT), help="收益率文件路径（支持CSV/XLSX）")
    parser.add_argument("--yield-column", default="", help="收益率目标列名（如 十年期国债收益率）")
    parser.add_argument("--yield-date-column", default="", help="收益率数据日期列名")
    parser.add_argument("--model-name", default=MODEL_NAME, help="Kronos 模型名或本地路径")
    parser.add_argument("--tokenizer-name", default=TOKENIZER_NAME, help="Kronos Tokenizer 名或本地路径")
    parser.add_argument("--local-files-only", action="store_true", help="仅从本地加载模型，不联网")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="输出CSV路径")
    parser.add_argument("--lookback", type=int, default=LOOKBACK, help="历史窗口长度")
    parser.add_argument("--pred-len", type=int, default=PREDICT_HORIZON, help="预测交易日数量")
    parser.add_argument("--sample-count", type=int, default=N_SAMPLES, help="采样次数")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE, help="采样温度")
    parser.add_argument("--top-p", type=float, default=TOP_P, help="top-p采样")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    futures_input = Path(args.futures_input)
    if not futures_input.exists():
        raise FileNotFoundError(f"期货数据文件不存在: {futures_input}")

    yield_input = Path(args.yield_input) if args.yield_input else DEFAULT_YIELD_INPUT
    output_path = Path(args.output)

    print("读取期货数据...")
    fdf = load_table_auto(futures_input)

    date_col = resolve_col(fdf, ["日期", "交易日", "date", "timestamp"], "日期")
    open_col = resolve_col(fdf, ["开盘价", "open"], "开盘价")
    high_col = resolve_col(fdf, ["最高价", "high"], "最高价")
    low_col = resolve_col(fdf, ["最低价", "low"], "最低价")
    close_col = resolve_col(fdf, ["收盘价", "close"], "收盘价")
    volume_col = resolve_col(fdf, ["成交量", "volume"], "成交量")

    futures_clean = pd.DataFrame()
    futures_clean["date"] = parse_date_series(fdf[date_col], "期货日期")
    futures_clean["开盘价"] = pd.to_numeric(fdf[open_col], errors="coerce")
    futures_clean["最高价"] = pd.to_numeric(fdf[high_col], errors="coerce")
    futures_clean["最低价"] = pd.to_numeric(fdf[low_col], errors="coerce")
    futures_clean["收盘价"] = pd.to_numeric(fdf[close_col], errors="coerce")
    futures_clean["成交量"] = pd.to_numeric(fdf[volume_col], errors="coerce")

    for optional_col in ["持仓量", "open_interest", "oi", "成交额", "amount"]:
        if optional_col in fdf.columns:
            futures_clean[optional_col] = pd.to_numeric(fdf[optional_col], errors="coerce")

    futures_clean = (
        futures_clean.dropna(subset=["date", "开盘价", "最高价", "最低价", "收盘价", "成交量"])
        .sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )

    print("读取收益率数据...")
    yield_df = load_yield_series(
        yield_path=yield_input,
        yield_col_name=args.yield_column or None,
        yield_date_col_name=args.yield_date_column or None,
    )

    merged_df = build_model_input(futures_clean, yield_df)
    print(f"并表后样本区间：{merged_df['date'].min()} 至 {merged_df['date'].max()}")
    print(f"并表后样本数：{len(merged_df)}")

    if len(merged_df) < args.lookback:
        raise ValueError(f"历史数据不足 {args.lookback} 天，实际只有 {len(merged_df)} 天")

    x_df = merged_df[["open", "high", "low", "close", "volume", "amount"]].iloc[-args.lookback:].reset_index(drop=True)
    x_timestamp = merged_df["date"].iloc[-args.lookback:].reset_index(drop=True)

    last_date = merged_df["date"].iloc[-1]
    y_timestamp = build_future_trading_days(last_date, args.pred_len)

    print("加载 Kronos 模型...")
    if HF_ENDPOINT:
        os.environ["HF_ENDPOINT"] = HF_ENDPOINT

    try:
        tokenizer = KronosTokenizer.from_pretrained(
            args.tokenizer_name,
            local_files_only=args.local_files_only or LOCAL_FILES_ONLY,
        )
        model = Kronos.from_pretrained(
            args.model_name,
            local_files_only=args.local_files_only or LOCAL_FILES_ONLY,
        )
    except Exception as e:
        raise RuntimeError(
            "模型加载失败。常见原因：\n"
            "1) 无法访问 huggingface.co（网络超时）\n"
            "2) 本地缓存不完整\n\n"
            "可选修复：\n"
            "- 在终端设置镜像后重试: set HF_ENDPOINT=https://hf-mirror.com\n"
            "- 或手动下载模型到本地目录，并将 MODEL_NAME/TOKENIZER_NAME 改为本地路径\n"
        ) from e

    predictor = KronosPredictor(model, tokenizer, max_context=512)

    print("开始预测十年期国债收益率...")
    pred_df = predictor.predict(
        df=x_df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=args.pred_len,
        T=args.temperature,
        top_p=args.top_p,
        sample_count=args.sample_count,
        verbose=True,
    )

    pred_yield = pred_df["close"].to_numpy()

    print(f"\n预测结果（未来 {args.pred_len} 个交易日的十年期国债收益率）：")
    for i, yv in enumerate(pred_yield, 1):
        print(f"第 {i} 天: {yv:.6f}")

    result_df = pd.DataFrame(
        {
            "预测日期": y_timestamp,
            "预测十年国债收益率": pred_yield,
        }
    )
    result_df["预测变化(bp)"] = result_df["预测十年国债收益率"].diff().fillna(0.0) * 100.0
    result_df["预测日期"] = result_df["预测日期"].dt.strftime("%Y-%m-%d")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n预测结果已保存至 '{output_path}'")


if __name__ == "__main__":
    main()