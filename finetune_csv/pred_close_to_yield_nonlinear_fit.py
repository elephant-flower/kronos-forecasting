import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PRED_COMPARE_CSV = (
    PROJECT_ROOT
    / "figures"
    / "rolling_215x5_20260225_20260323"
    / "kronos_rolling_5d_close_compare.csv"
)
DEFAULT_ACTUAL_CLOSE_CSV = WORKSPACE_ROOT / "十年国债主连.csv"
DEFAULT_YIELD_XLSX = WORKSPACE_ROOT / "中债国债到期收益率10年.xlsx"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "figures" / "nonlinear_price_to_yield_fulltrain"


def configure_matplotlib_fonts() -> None:
    # Use common CJK-capable fonts on Windows/Linux/macOS to avoid Chinese glyph warnings.
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train on historical actual close->yield and test on future window using predicted close inputs. "
            "Generate trend plots, model ranking, and prediction diagnostics."
        )
    )
    parser.add_argument("--pred-compare-csv", default=str(DEFAULT_PRED_COMPARE_CSV), help="CSV containing date and pred_close for test period")
    parser.add_argument("--actual-close-csv", default=str(DEFAULT_ACTUAL_CLOSE_CSV), help="CSV containing historical actual futures close")
    parser.add_argument("--yield-xlsx", default=str(DEFAULT_YIELD_XLSX), help="Excel/CSV containing 10Y yield")

    parser.add_argument("--train-start", default="2022-01-04", help="Train start date")
    parser.add_argument("--train-end", default="2026-02-24", help="Train end date")
    parser.add_argument("--test-start", default="2026-02-25", help="Test start date")
    parser.add_argument("--test-end", default="2026-03-23", help="Test end date")

    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory to save outputs")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for tree models")
    return parser.parse_args()


def resolve_column(columns: pd.Index, candidates: List[str], role: str) -> str:
    for c in candidates:
        if c in columns:
            return c
    raise ValueError(f"Missing {role} column. Candidates: {candidates}")


def load_yield(yield_path: Path) -> pd.DataFrame:
    if not yield_path.exists():
        raise FileNotFoundError(f"Yield file not found: {yield_path}")

    if yield_path.suffix.lower() in {".xlsx", ".xls"}:
        raw = pd.read_excel(yield_path)
    else:
        raw = pd.read_csv(yield_path)

    date_col = resolve_column(raw.columns, ["指标名称", "日期", "交易日", "date", "timestamp", "timestamps"], "yield date")
    value_col = resolve_column(
        raw.columns,
        ["中债国债到期收益率:10年", "十年期国债收益率", "yield_10y_real_pct", "yield", "close"],
        "10y yield",
    )

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(raw[date_col], format="mixed", errors="coerce")
    out["yield_10y_real_pct"] = pd.to_numeric(raw[value_col], errors="coerce")
    out = out.dropna(subset=["date", "yield_10y_real_pct"]).sort_values("date")
    out = out.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return out


def load_actual_close(actual_close_csv: Path) -> pd.DataFrame:
    if not actual_close_csv.exists():
        raise FileNotFoundError(f"Actual close csv not found: {actual_close_csv}")

    raw = pd.read_csv(actual_close_csv)
    date_col = resolve_column(raw.columns, ["日期", "交易日", "date", "timestamp", "timestamps"], "actual date")
    close_col = resolve_column(raw.columns, ["收盘价", "close", "actual_close"], "actual close")

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(raw[date_col], errors="coerce")
    out["actual_close"] = pd.to_numeric(raw[close_col], errors="coerce")
    out = out.dropna(subset=["date", "actual_close"]).sort_values("date")
    out = out.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return out


def load_pred_close(pred_compare_csv: Path) -> pd.DataFrame:
    if not pred_compare_csv.exists():
        raise FileNotFoundError(f"Pred compare csv not found: {pred_compare_csv}")

    df = pd.read_csv(pred_compare_csv)
    required = ["date", "pred_close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in pred compare csv: {missing}")

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df["date"], errors="coerce")
    out["pred_close"] = pd.to_numeric(df["pred_close"], errors="coerce")
    out = out.dropna(subset=["date", "pred_close"]).sort_values("date")
    out = out.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return out


def build_dataset(actual_close_csv: Path, yield_path: Path, pred_compare_csv: Path) -> pd.DataFrame:
    actual_df = load_actual_close(actual_close_csv)
    yield_df = load_yield(yield_path)
    pred_df = load_pred_close(pred_compare_csv)

    base = actual_df.merge(yield_df, on="date", how="inner")
    base = base.merge(pred_df, on="date", how="left")
    base = base.sort_values("date").reset_index(drop=True)
    return base


def select_period(df: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame:
    out = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
    out = out.sort_values("date").reset_index(drop=True)
    return out


def build_modeling_input(
    base_df: pd.DataFrame,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    use_pred_close_in_test: bool,
) -> pd.DataFrame:
    out = base_df.copy()

    out["close_input"] = out["actual_close"]
    test_mask = (out["date"] >= test_start) & (out["date"] <= test_end)
    if use_pred_close_in_test:
        out.loc[test_mask, "close_input"] = out.loc[test_mask, "pred_close"]

    out = out.dropna(subset=["yield_10y_real_pct", "close_input"]).reset_index(drop=True)
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["close_input_lag1"] = x["close_input"].shift(1)
    x["close_input_lag2"] = x["close_input"].shift(2)
    x["close_input_diff1"] = x["close_input"].diff(1)
    x["close_input_ret1"] = x["close_input"].pct_change(1)
    x["close_input_ma3"] = x["close_input"].rolling(3).mean()
    x["close_input_ma5"] = x["close_input"].rolling(5).mean()
    x["close_input_std3"] = x["close_input"].rolling(3).std()
    x["day_of_week"] = x["date"].dt.dayofweek
    required = [
        "date",
        "yield_10y_real_pct",
        "close_input",
        "close_input_lag1",
        "close_input_lag2",
        "close_input_diff1",
        "close_input_ret1",
        "close_input_ma3",
        "close_input_ma5",
        "close_input_std3",
        "day_of_week",
    ]
    x = x.dropna(subset=required).reset_index(drop=True)
    return x


def split_by_date(
    feat_df: pd.DataFrame,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = feat_df[(feat_df["date"] >= train_start) & (feat_df["date"] <= train_end)].copy()
    test_df = feat_df[(feat_df["date"] >= test_start) & (feat_df["date"] <= test_end)].copy()

    train_df = train_df.sort_values("date").reset_index(drop=True)
    test_df = test_df.sort_values("date").reset_index(drop=True)

    if len(train_df) < 50:
        raise ValueError(f"Train rows too few: {len(train_df)}. Please expand train date range.")
    if len(test_df) < 5:
        raise ValueError(f"Test rows too few: {len(test_df)}. Please expand test date range.")
    return train_df, test_df


def build_models(random_state: int, n_train: int) -> Dict[str, Pipeline]:
    numeric_features = [
        "close_input",
        "close_input_lag1",
        "close_input_lag2",
        "close_input_diff1",
        "close_input_ret1",
        "close_input_ma3",
        "close_input_ma5",
        "close_input_std3",
        "day_of_week",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        ],
        remainder="drop",
    )

    knn_k = max(2, min(5, int(np.sqrt(max(2, n_train)))))

    return {
        "LinearRegression": Pipeline(
            steps=[
                ("pre", preprocessor),
                ("model", LinearRegression()),
            ]
        ),
        "Poly2_Ridge": Pipeline(
            steps=[
                ("pre", preprocessor),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "Poly3_Ridge": Pipeline(
            steps=[
                ("pre", preprocessor),
                ("poly", PolynomialFeatures(degree=3, include_bias=False)),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "SVR_RBF": Pipeline(
            steps=[
                ("pre", preprocessor),
                ("model", SVR(kernel="rbf", C=3.0, epsilon=0.01, gamma="scale")),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("pre", preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=300,
                        max_depth=4,
                        min_samples_leaf=2,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "GradientBoosting": Pipeline(
            steps=[
                ("pre", preprocessor),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=300,
                        learning_rate=0.03,
                        max_depth=2,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "KNN": Pipeline(
            steps=[
                ("pre", preprocessor),
                ("model", KNeighborsRegressor(n_neighbors=knn_k, weights="distance")),
            ]
        ),
    }


def trend_rebase_to_100(series: pd.Series) -> pd.Series:
    first = float(series.iloc[0])
    if abs(first) < 1e-12:
        # Fallback for near-zero baseline.
        s = (series - series.mean()) / (series.std(ddof=0) + 1e-12)
        return 100.0 + 10.0 * s
    return (series / first) * 100.0


def plot_series_comparison(df: pd.DataFrame, output_png: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    x = df["date"]

    ax1 = axes[0]
    ax1.plot(x, df["actual_close"], color="#1f77b4", linewidth=1.8, marker="o", label="Actual Futures Close")
    if "pred_close" in df.columns and df["pred_close"].notna().any():
        ax1.plot(x, df["pred_close"], color="#17becf", linewidth=1.8, marker="^", linestyle="--", label="Pred Futures Close (test)")
    ax1.set_ylabel("Futures Close")
    ax1.grid(True, alpha=0.25)

    ax1b = ax1.twinx()
    ax1b.plot(
        x,
        df["yield_10y_real_pct"],
        color="#d62728",
        linewidth=2.0,
        marker="s",
        linestyle="--",
        label="10Y Yield (%)",
    )
    ax1b.set_ylabel("10Y Yield (%)")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="best")
    ax1.set_title("Raw Scale (Dual Axis): Futures Close vs 10Y Yield")

    ax2 = axes[1]
    idx_price = trend_rebase_to_100(df["close_input"])
    idx_yield = trend_rebase_to_100(df["yield_10y_real_pct"])
    ax2.plot(x, idx_price, color="#1f77b4", linewidth=2.0, marker="o", label="Model Input Close (Index=100)")
    ax2.plot(x, idx_yield, color="#d62728", linewidth=2.0, marker="s", linestyle="--", label="10Y Yield (Index=100)")
    ax2.set_title("Trend-Aligned Scale: Rebased Index for Shape Comparison")
    ax2.set_ylabel("Rebased Index")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="best")

    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=170)
    plt.close(fig)


def evaluate_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    models: Dict[str, Pipeline],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Pipeline]]:
    feature_cols = [
        "close_input",
        "close_input_lag1",
        "close_input_lag2",
        "close_input_diff1",
        "close_input_ret1",
        "close_input_ma3",
        "close_input_ma5",
        "close_input_std3",
        "day_of_week",
    ]
    target_col = "yield_10y_real_pct"

    x_train = train_df[feature_cols]
    y_train = train_df[target_col].to_numpy()
    x_test = test_df[feature_cols]
    y_test = test_df[target_col].to_numpy()

    metrics_rows: List[dict] = []
    pred_df = pd.DataFrame({"date": test_df["date"], "y_true": y_test})
    train_pred_df = pd.DataFrame({"date": train_df["date"], "y_true": y_train})
    fitted_models: Dict[str, Pipeline] = {}

    for model_name, model in models.items():
        model.fit(x_train, y_train)
        y_train_pred = model.predict(x_train)
        y_pred = model.predict(x_test)
        train_pred_df[model_name] = y_train_pred
        pred_df[model_name] = y_pred
        fitted_models[model_name] = model

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        if len(y_test) >= 2:
            y_true_diff = np.sign(np.diff(y_test))
            y_pred_diff = np.sign(np.diff(y_pred))
            dir_acc = float((y_true_diff == y_pred_diff).mean())
        else:
            dir_acc = np.nan

        metrics_rows.append(
            {
                "model": model_name,
                "mae": float(mae),
                "rmse": float(rmse),
                "r2": float(r2),
                "directional_accuracy": dir_acc,
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values(["mae", "rmse"], ascending=True).reset_index(drop=True)
    return metrics_df, pred_df, train_pred_df, fitted_models


def predict_with_fitted_models(test_df: pd.DataFrame, fitted_models: Dict[str, Pipeline]) -> pd.DataFrame:
    feature_cols = [
        "close_input",
        "close_input_lag1",
        "close_input_lag2",
        "close_input_diff1",
        "close_input_ret1",
        "close_input_ma3",
        "close_input_ma5",
        "close_input_std3",
        "day_of_week",
    ]

    x_test = test_df[feature_cols]
    out = pd.DataFrame({"date": test_df["date"], "y_true": test_df["yield_10y_real_pct"].to_numpy()})
    for model_name, model in fitted_models.items():
        out[model_name] = model.predict(x_test)
    return out


def plot_test_predictions(pred_df: pd.DataFrame, metrics_df: pd.DataFrame, output_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 6))

    x = pd.to_datetime(pred_df["date"])
    ax.plot(x, pred_df["y_true"], color="black", linewidth=2.2, marker="o", label="Actual 10Y Yield (%)")

    top_models = metrics_df["model"].head(3).tolist()
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for color, model_name in zip(palette, top_models):
        ax.plot(x, pred_df[model_name], linewidth=1.9, marker="s", linestyle="--", color=color, label=f"{model_name} (pred)")

    ax.set_title("Test Window: Actual vs Predicted Yield (Top-3 Models by MAE)")
    ax.set_xlabel("Date")
    ax.set_ylabel("10Y Yield (%)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=170)
    plt.close(fig)


def plot_train_fit(train_pred_df: pd.DataFrame, metrics_df: pd.DataFrame, output_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 6))

    x = pd.to_datetime(train_pred_df["date"])
    ax.plot(x, train_pred_df["y_true"], color="black", linewidth=1.8, alpha=0.8, label="训练集真实10Y收益率(%)")

    top_models = metrics_df["model"].head(3).tolist()
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for color, model_name in zip(palette, top_models):
        ax.plot(x, train_pred_df[model_name], linewidth=1.5, alpha=0.8, color=color, label=f"{model_name} 训练拟合")

    ax.set_title("训练集拟合效果: 真实 vs 预测(按测试集MAE前3模型)")
    ax.set_xlabel("Date")
    ax.set_ylabel("10Y Yield (%)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=170)
    plt.close(fig)


def plot_test_dual_input_top3(
    pred_df_pred_input: pd.DataFrame,
    pred_df_actual_input: pd.DataFrame,
    metrics_df: pd.DataFrame,
    output_png: Path,
) -> None:
    top_models = metrics_df["model"].head(3).tolist()
    fig, axes = plt.subplots(3, 1, figsize=(14, 13), sharex=True)

    x = pd.to_datetime(pred_df_pred_input["date"])
    for ax, model_name in zip(axes, top_models):
        ax.plot(x, pred_df_pred_input["y_true"], color="black", linewidth=2.0, marker="o", label="实际收益率")
        ax.plot(
            x,
            pred_df_actual_input[model_name],
            color="#1f77b4",
            linewidth=1.8,
            marker="s",
            linestyle="--",
            label="测试期真实收盘价预测收益率",
        )
        ax.plot(
            x,
            pred_df_pred_input[model_name],
            color="#d62728",
            linewidth=1.8,
            marker="^",
            linestyle="-.",
            label="测试期预测收盘价预测收益率",
        )
        ax.set_title(f"{model_name} - 测试期三曲线对比")
        ax.set_ylabel("10Y Yield (%)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")

    axes[-1].set_xlabel("Date")
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=170)
    plt.close(fig)


def save_method_recommendation(metrics_df: pd.DataFrame, output_md: Path) -> None:
    rec_lines = [
        "# 期货收盘价到10Y收益率建模建议",
        "",
        "## 为什么需要非线性方法",
        "- 期货收盘价到收益率的映射通常不是线性的，而且会随市场阶段变化。",
        "- 滞后项和动量特征可以捕捉价格与利率之间的领先/滞后关系。",
        "- 使用较长历史真实样本训练，比只在短测试窗口拟合更稳定。",
        "",
        "## 推荐的传统/机器学习方法",
        "- 多项式回归(2/3阶): 可解释性强，适合作为平滑非线性基线。",
        "- SVR(RBF核): 适合中小样本非线性拟合，带有间隔控制。",
        "- 随机森林/梯度提升树: 能捕捉变量交互与阈值效应。",
        "- KNN回归: 当局部相似状态有效时可作为对照基线。",
        "",
        "## 当前实验排名(按测试集MAE, 越小越好)",
    ]

    for i, row in metrics_df.iterrows():
        rec_lines.append(
            f"{i + 1}. {row['model']}: MAE={row['mae']:.6f}, RMSE={row['rmse']:.6f}, "
            f"R2={row['r2']:.6f}, 方向准确率={row['directional_accuracy']:.3f}"
        )

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(rec_lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    configure_matplotlib_fonts()

    pred_compare_csv = Path(args.pred_compare_csv)
    actual_close_csv = Path(args.actual_close_csv)
    yield_xlsx = Path(args.yield_xlsx)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_start = pd.to_datetime(args.train_start)
    train_end = pd.to_datetime(args.train_end)
    test_start = pd.to_datetime(args.test_start)
    test_end = pd.to_datetime(args.test_end)

    if not (train_start <= train_end < test_start <= test_end):
        raise ValueError("Date constraint must satisfy: train_start <= train_end < test_start <= test_end")

    base_df = build_dataset(actual_close_csv=actual_close_csv, yield_path=yield_xlsx, pred_compare_csv=pred_compare_csv)
    model_df_pred_input = build_modeling_input(
        base_df=base_df,
        test_start=test_start,
        test_end=test_end,
        use_pred_close_in_test=True,
    )
    model_df_pred_input = select_period(model_df_pred_input, start_date=train_start, end_date=test_end)

    model_df_actual_input = build_modeling_input(
        base_df=base_df,
        test_start=test_start,
        test_end=test_end,
        use_pred_close_in_test=False,
    )
    model_df_actual_input = select_period(model_df_actual_input, start_date=train_start, end_date=test_end)

    feat_df_pred_input = build_features(model_df_pred_input)
    feat_df_actual_input = build_features(model_df_actual_input)

    train_df, test_df_pred_input = split_by_date(
        feat_df=feat_df_pred_input,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
    )
    _, test_df_actual_input = split_by_date(
        feat_df=feat_df_actual_input,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
    )

    trend_png = output_dir / "close_vs_yield_trend_train_test.png"
    modeling_csv = output_dir / "modeling_dataset.csv"
    metrics_csv = output_dir / "model_metrics.csv"
    pred_csv = output_dir / "test_predictions.csv"
    pred_png = output_dir / "test_predictions_top3.png"
    pred_dual_csv = output_dir / "test_predictions_dual_input.csv"
    pred_dual_png = output_dir / "test_predictions_dual_input_top3_subplots.png"
    train_fit_png = output_dir / "train_fit_top3.png"
    rec_md = output_dir / "method_recommendation.md"

    plot_series_comparison(model_df_pred_input, trend_png)

    models = build_models(random_state=args.random_state, n_train=len(train_df))
    metrics_df, pred_df, train_pred_df, fitted_models = evaluate_models(
        train_df=train_df,
        test_df=test_df_pred_input,
        models=models,
    )
    pred_df_actual_input = predict_with_fitted_models(test_df=test_df_actual_input, fitted_models=fitted_models)

    pred_dual_df = pred_df[["date", "y_true"]].copy()
    for model_name in metrics_df["model"].tolist():
        pred_dual_df[f"{model_name}_pred_close"] = pred_df[model_name]
        pred_dual_df[f"{model_name}_actual_close"] = pred_df_actual_input[model_name]

    model_df_pred_input.to_csv(modeling_csv, index=False, encoding="utf-8-sig")
    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8-sig")
    pred_df.to_csv(pred_csv, index=False, encoding="utf-8-sig")
    pred_dual_df.to_csv(pred_dual_csv, index=False, encoding="utf-8-sig")
    plot_test_predictions(pred_df, metrics_df, pred_png)
    plot_test_dual_input_top3(pred_df, pred_df_actual_input, metrics_df, pred_dual_png)
    plot_train_fit(train_pred_df, metrics_df, train_fit_png)
    save_method_recommendation(metrics_df, rec_md)

    best = metrics_df.iloc[0]

    print("=" * 80)
    print(f"Base rows (actual close + yield): {len(base_df)}")
    print(f"Model rows in range: {len(model_df_pred_input)}, after feature rows(pred-input): {len(feat_df_pred_input)}")
    print(f"Train period: {train_start.date()} -> {train_end.date()}")
    print(f"Test period:  {test_start.date()} -> {test_end.date()}")
    print(f"Train rows: {len(train_df)}, Test rows: {len(test_df_pred_input)}")
    print(f"Saved trend plot:      {trend_png}")
    print(f"Saved modeling csv:    {modeling_csv}")
    print(f"Saved metrics csv:     {metrics_csv}")
    print(f"Saved prediction csv:  {pred_csv}")
    print(f"Saved pred plot:       {pred_png}")
    print(f"Saved dual pred csv:   {pred_dual_csv}")
    print(f"Saved dual pred plot:  {pred_dual_png}")
    print(f"Saved train-fit plot:  {train_fit_png}")
    print(f"Saved recommendation:  {rec_md}")
    print("-" * 80)
    print(
        "Best model by MAE: "
        f"{best['model']} (MAE={best['mae']:.6f}, RMSE={best['rmse']:.6f}, R2={best['r2']:.6f}, DirAcc={best['directional_accuracy']:.3f})"
    )


if __name__ == "__main__":
    main()
