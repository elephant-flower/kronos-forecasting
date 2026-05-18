# Kronos 国债期货K线预测 — 十年国债收益率预测

<div align="center">

基于 [Kronos](https://github.com/shiyu-coder/Kronos)（AAAI 2026）金融K线基础模型，利用国债期货多维特征（OHLCVA）直接预测**十年期国债收益率**的项目。

</div>

## 📋 项目概述

本项目在 Kronos 预训练模型基础上，针对**十年国债期货**进行预测，主要包含两条链路：

### 链路A：直接预测十年期国债收益率（主线）
将十年期国债收益率映射到 Kronos 的 `close` 通道，输入国债期货主连的 OHLCVA 多维特征，直接输出未来 N 个交易日的收益率预测。

### 链路B：预测期货K线 + 后处理转换收益率
先预测期货的 OHLCVA K线，再通过 CTD 券转换因子将预测收盘价转换为隐含到期收益率（YTM），与中债实际收益率对比评估。

### 配套功能
- **滚动回测**：在历史日期上滚动预测，与真实值对比，支持自动寻参
- **微调链路**：支持在自有 CSV 数据上微调 Tokenizer 和 Base Model
- **Web 可视化**：Flask WebUI 提供图形化操作界面

> **注意**：国债期货收盘价 → 收益率的转换效果仍在持续改进中，因此本仓库同时保留了 K 线预测结果（期货收盘价）相关的脚本和图表，便于对比分析。

---

## 🗂️ 项目结构

```
Kronos/
├── data_processing.py              # [主线] 期货特征→直接预测收益率（主入口）
├── historical_close_compare_plot.py # [回测] 滚动历史预测 vs 实际对比+自动寻参
├── postprocess_bond_returns.py     # [后处理] 预测收盘价→YTM转换+中债对比
│
├── model/                          # Kronos 模型核心
│   ├── __init__.py                 # 统一导出 KronosTokenizer / Kronos / KronosPredictor
│   ├── kronos.py                   # 模型主体实现
│   └── module.py                   # 底层网络组件（BSQ、TransformerBlock等）
│
├── finetune/                       # Qlib 微调链路（股票多标的）
│   ├── config.py                   # 微调全局配置
│   ├── dataset.py                  # 训练用 Dataset
│   ├── qlib_data_preprocess.py     # Qlib 数据预处理
│   ├── train_tokenizer.py          # Tokenizer 分布式训练
│   ├── train_predictor.py          # Predictor 分布式训练
│   ├── qlib_test.py               # 推理生成信号+Qlib回测
│   └── utils/
│
├── finetune_csv/                   # CSV 微调链路（单CSV数据）
│   ├── config_loader.py            # YAML 配置加载
│   ├── finetune_tokenizer.py       # Tokenizer 微调
│   ├── finetune_base_model.py      # Base Model 微调
│   ├── train_sequential.py         # 串行编排训练流程
│   ├── predict_original_kline_last10_plot.py  # K线预测+可视化（被其他脚本依赖）
│   ├── rolling_kline_yield_compare.py        # 滚动窗口预测+收益率转换对比
│   ├── pred_close_to_yield_nonlinear_fit.py  # 非线性拟合收盘价→收益率
│   ├── prepare_bond_yield_finetune_data.py   # 准备微调训练数据
│   ├── configs/                    # 微调配置文件
│   │   └── config_bond_yield_10y_daily.yaml
│   ├── data/                       # 微调用数据
│   │   └── bond_yield_finetune.csv
│   └── finetuned/                  # 微调产出（已训练权重）
│       └── bond_yield_10y_daily/
│
├── webui/                          # Web 可视化界面
│   ├── app.py                      # Flask 后端主程序
│   ├── run.py                      # 启动器
│   ├── templates/index.html        # 前端页面
│   └── requirements.txt            # WebUI 额外依赖
│
├── tests/                          # 回归测试
│   ├── test_kronos_regression.py
│   └── data/                       # 回归测试基准数据
│
├── data/                           # 数据文件
│   └── ten_year_bond_for_webui.csv # WebUI 用数据
│
├── figures/                        # 预测结果图表（保留）
│   ├── kronos_original_5d_history_vs_pred10_kline.png  # K线预测对比图
│   ├── kronos_probabilistic_*.png                      # 概率预测可视化
│   ├── kronos_pred_close_to_10y_yield_compare.png      # 收盘价→收益率转换对比
│   └── ...                         # 对应的 CSV 数据文件
│
├── docs/                           # 项目文档
│   ├── 项目运行指南.md              # 运行顺序与脚本说明
│   ├── 微调方案说明.md              # 将目标变量改为收益率的方案说明
│   ├── 收益率转换_方法对比与评估.md  # 收益率转换路径对比与评估
│   └── Kronos模型原理.md            # Kronos 模型原理科普
│
├── requirements.txt                # Python 依赖
├── .gitignore
└── LICENSE
```

---

## 🚀 快速开始

### 环境要求

- Python 3.10+
- PyTorch 2.0+
- 网络：首次运行需从 Hugging Face 下载模型权重（约 100MB）

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行主线预测（直接预测收益率）

```bash
python data_processing.py \
    --futures-input "十年国债主连.csv" \
    --yield-input "中债国债到期收益率10年.xlsx" \
    --yield-column "中债国债到期收益率:10年" \
    --lookback 256 \
    --pred-len 10
```

输出：`十年国债收益率_预测结果.csv`

### 滚动回测对比

```bash
python historical_close_compare_plot.py \
    --mode last-n \
    --last-n 10 \
    --lookback 64
```

### 期货收盘价 → 收益率转换对比

```bash
python postprocess_bond_returns.py \
    --pred-csv "./figures/kronos_original_5d_pred_last10.csv" \
    --actual-kline-csv "./十年国债主连.csv"
```

### 启动 WebUI

```bash
cd webui
python run.py
# 浏览器访问 http://localhost:7070
```

### CSV 微调

```bash
# 编辑 finetune_csv/configs/config_bond_yield_10y_daily.yaml 配置路径
python finetune_csv/train_sequential.py --config finetune_csv/configs/config_bond_yield_10y_daily.yaml
```

---

## 📊 预测链路说明

本项目的核心预测链路分为两条路径：

### 链路A：直接预测收益率（主线，推荐）

```
国债期货 OHLCVA → Kronos 模型 → 十年期国债收益率（直接输出）
```

- `data_processing.py` 将收益率映射到 Kronos 的 `close` 通道，直接预测收益率
- 使用期货多维特征（开高低收+成交量+持仓量/成交额）作为输入
- 支持通过 `--yield-input` 参数指定外部收益率文件
- 输出：`十年国债收益率_预测结果.csv`

### 链路B：预测期货K线 → 转换收益率（辅助）

```
国债期货 OHLCVA → Kronos 模型 → 预测OHLCVA → CTD转换因子 → 隐含YTM
```

- `historical_close_compare_plot.py` 在历史日期上滚动预测，对比预测K线与实际K线
- `postprocess_bond_returns.py` 将预测的期货收盘价按 CTD 券口径转换为收益率
- 用于与中债实际收益率对比，评估转换层误差

---

## 📚 文档索引

| 文档 | 说明 |
|---|---|
| [docs/项目运行指南.md](docs/项目运行指南.md) | 各脚本详细说明与推荐运行顺序 |
| [docs/微调方案说明.md](docs/微调方案说明.md) | 将预测目标改为收益率的方案设计 |
| [docs/收益率转换_方法对比与评估.md](docs/收益率转换_方法对比与评估.md) | 三条收益率转换路径的详细对比 |
| [docs/Kronos模型原理.md](docs/Kronos模型原理.md) | Kronos 模型框架与原理解析 |
| [finetune_csv/README.md](finetune_csv/README.md) | CSV 微调链路详细说明 |
| [webui/README.md](webui/README.md) | WebUI 使用说明 |

---

## 📜 引用

本项目基于 Kronos 模型开发，Kronos 论文已被 AAAI 2026 接收：

```bibtex
@article{kronos2025,
  title={Kronos: A Foundation Model for the Language of Financial Markets},
  author={...},
  journal={arXiv preprint arXiv:2508.02739},
  year={2025}
}
```

