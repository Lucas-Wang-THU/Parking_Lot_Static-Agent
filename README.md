# Parking_lot_static

> 停车场 **车辆数时间序列** 预测 · LSTM / Transformer 训练评估 · LLM Agent 运营看板

基于 `dataset/DJI_00xx` 各 clip 的 `vehicle_count`（5s 采样）做滑窗预测；**窗口不跨 clip 拼接**。可选导出 LLM JSON、挂载预测 run，在浏览器中与「停车场管理者 Agent」对话并查看曲线、泊位示意、收入与管理建议时间线。

---

## 目录

| 章节 | 内容 |
|------|------|
| [系统概览](#系统概览) | 数据流与模块关系 |
| [快速开始](#快速开始) | 环境、训练、预测 |
| [Agent 与 Web 看板](#agent-与-web-看板) | 密钥、启动、界面说明 |
| [数据集约定](#数据集约定) | `dataset/` 目录结构 |
| [仓库结构](#仓库结构) | 主要目录说明 |
| [脚本与产出](#脚本与产出) | 命令与 `result/` 文件 |

---

## 系统概览

```mermaid
flowchart TB
  subgraph Data["数据层"]
    RAW["data/ 原始 DLP"]
    DS["dataset/DJI_*/timeseries_5s.csv"]
    LLM["LLM_data/*_parking_lot_llm_5s.json"]
    RAW --> DS
    DS --> LLM
  end

  subgraph Train["训练 / 评估"]
    TR["train.py"]
    PR["predict.py"]
    FF["forecast_future.py"]
    DS --> TR
    TR --> RUN["result/&lt;timestamp&gt;/"]
    RUN --> PR
    PR --> LLMJSON["test_predictions_llm.json<br/>parking_operation_forecast_llm.json"]
    RUN --> FF
  end

  subgraph Agent["Agent + 看板"]
    RA["run_agent.py"]
    GU["GUI_utils/server.py"]
    SK["skill_utils/ 工具"]
    RA --> GU
    GU --> SK
    LLM --> SK
    LLMJSON --> SK
    GU --> UI["浏览器看板<br/>图表 · 对话 · 建议时间线"]
  end
```

| 能力 | 说明 |
|------|------|
| **模型** | `model/lstm_model.py`、`model/transformer_model.py`（`config.yaml` 切换） |
| **评估** | 测试集 MAE / RMSE、`test_predictions.png`、LLM 对齐 JSON |
| **运营曲线** | `horizon==1` 时近 7 天 + 约 3 个月自回归（`parking_operation_forecast_llm.json`） |
| **Agent 工具** | 选场、时序查询、预测挂载、泊位合规、收费/收入估算、多场 CSV 分析等 |
| **看板** | 手风琴分区、ECharts 曲线、管理建议摘录时间线、北京路侧收费标准 |

---

## 快速开始

**环境**：Python 3.10+（Windows / Linux / macOS）

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
```

`requirements.txt` 已包含训练依赖与 Agent 所需的 `openai` SDK。

### 训练

```bash
python train.py --config config.yaml
```

产出目录：`result/<timestamp>/`（含 `best_model.pt`、`metrics.json` 等）。

### 测试集评估与 LLM 导出

```bash
python predict.py --run-dir result\20260421_123749
# 可选：指定权重
python predict.py --run-dir result\20260421_123749 --checkpoint model_pt\LSTM.pt
```

### 长期统计预测（自回归）

```bash
python forecast_future.py
# 或：python forecast_future.py --run-dir result\20260421_123749
```

---

## Agent 与 Web 看板

### 配置 API 密钥

**不要**把密钥写入仓库。在运行 `run_agent.py` 的**同一终端**中设置：

| 变量 | 说明 |
|------|------|
| `DEEPSEEK_API_KEY` | 推荐（默认兼容 `https://llmapi.paratera.com/v1`） |
| `OPENAI_API_KEY` | 其它 OpenAI 兼容网关时配合 `--api-base` |

```powershell
# Windows PowerShell
$env:DEEPSEEK_API_KEY = "sk-你的密钥"
python run_agent.py --check-llm   # 可选：仅测连通性
python run_agent.py
```

```bash
# Linux / macOS
export DEEPSEEK_API_KEY="sk-你的密钥"
python run_agent.py
```

### 启动方式

| 命令 / 参数 | 效果 |
|-------------|------|
| `python run_agent.py` | **默认**：本地 HTTP + 自动打开浏览器看板 |
| `--no-gui` | 仅终端对话 |
| `--gui-host` / `--gui-port` | 绑定地址（默认 `127.0.0.1:8765`） |
| `--gui-no-browser` | 不自动打开标签页 |
| `--llm-data-dir` | LLM JSON 目录（默认 `LLM_data/`） |
| `--prediction-run-dir` | 预测产物目录（默认 `temp/prediction_agent/`） |

### 看板布局（手风琴）

```mermaid
flowchart LR
  subgraph Left["左侧看板"]
    O["总览<br/>预测 Run · 多场分析"]
    C["当前场<br/>时序 · 几何 · 收入"]
    F["预测<br/>7 天 / 3 个月"]
    S["建议<br/>管理方时间线 · 工具误差"]
  end
  subgraph Right["右侧"]
    CH["Agent 对话"]
  end
  O --> C --> F --> S
  Left --- Right
```

| 区域 | 功能 |
|------|------|
| **总览** | 附加 `result/` 或 `temp/` 预测 run；运行多停车场 CSV 分析并**点击选场** |
| **当前场** | 摘要、LLM 折线、泊位平面图（可点击放大）、北京路侧收费档位与收入估算 |
| **预测** | `get_parking_operation_forecast` 曲线（展开分区时加载） |
| **建议 · A** | Agent 回复摘录时间线（`## 给管理方的建议` / 经营性建议等）；可定位到对话 |
| **建议 · B** | 测试集误差规则建议（`suggest_follow_up_actions`） |
| **运营建议汇整** | `get_agent_suggestions` 工具摘要 + 各场 CSV 小卡 |
| **顶栏** | **刷新** · **结束**（确认后关闭后端并尝试关闭页面） |
| **对话栏** | **结束对话**（仅清聊天/建议历史，不关服务）；`Ctrl+Enter` 发送，回车换行 |

选场：在多场分析或 CSV 小卡上点击 → `POST /api/select_parking_lot`（等价工具 `select_parking_lot`）。

前端：`GUI_utils/static/index.html`、`app.js`、`styles.css`（带 `?v=` 便于强刷缓存）。

---

## 数据集约定

`config.yaml` 默认：`dataset_root: dataset`，`time_column: relative_time_s`，`target_column: vehicle_count`。

```text
dataset/
  DJI_0001/
    timeseries_5s.csv
    train.csv
    val.csv
    test.csv
  DJI_0002/
    ...
  split_summary.json
```

每个 `DJI_00xx` 为一个 clip（通常对应单场/单段视频的时间序列）；**滑窗仅在 clip 内构建**。

---

## 仓库结构

```text
Parking_lot_static/
├── train.py / predict.py / forecast_future.py   # 训练与预测主流程
├── run_agent.py                                 # Agent + 默认 Web 看板
├── export_llm_data.py                           # 导出 LLM_data JSON
├── analyze_parking_lots.py                      # 多场 CSV 汇总（→ temp/）
├── config.yaml
├── dataset/          # 分 clip 时序 CSV
├── data/             # DLP 原始 bundle（几何、障碍等）
├── LLM_data/         # 每 clip LLM JSON
├── result/           # 训练 run 产出
├── temp/             # 看板默认预测目录、分析缓存、建议历史等
├── model/            # LSTM / Transformer 定义
├── model_pt/         # 可选导出权重
├── utils/            # 数据集、训练引擎、可视化
├── data_utils/       # DLP 预处理、泊位占用
├── agent_utils/      # Agent 会话与编排
├── skill_utils/      # OpenAI 工具与技能（含收费、预测、合规）
├── GUI_utils/        # HTTP 服务与静态看板
└── raw-data-processing/   # 原始数据处理（见子目录 README）
```

> **说明**：已移除历史空目录 `parking_viewer/`、`parking_agent/`（无代码引用；看板由 `GUI_utils/` + `run_agent.py` 提供）。

---

## 脚本与产出

### 常用脚本

| 脚本 | 作用 |
|------|------|
| `train.py` | 训练 + 验证；`--config`、`--epochs`、`--dataset-root` |
| `predict.py` | 测试集评估、图、`test_predictions_llm.json`；`horizon==1` 时写运营预测 JSON |
| `forecast_future.py` | 自回归未来区间统计 → `forecast_stats.json` |
| `export_llm_data.py` | 生成 `LLM_data/` 供 Agent 工具读取 |
| `run_agent.py` | 启动 Agent；默认 Web GUI |

### `result/<run>/` 主要文件

| 文件 | 含义 |
|------|------|
| `config_used.yaml` / `config_resolved.yaml` | 配置快照 |
| `best_model.pt` | 最优验证权重 |
| `metrics.json` / `test_metrics.json` | 训练 / 测试指标 |
| `test_predictions.npz` | 真值与预测数组 |
| `test_predictions_llm.json` | 测试窗级摘要（Agent / 看板） |
| `parking_operation_forecast_llm.json` | 7d + ~3 月运营曲线（`horizon==1`） |
| `test_predictions.png` | 时序 + 散点图（见 `utils/viz.py`） |
| `forecast_stats.json` | `forecast_future.py` 输出 |

### `test_predictions.png` 如何读？

- **左图**：测试集真值 vs 预测（可抽样），看整体趋势。
- **右图**：散点图，点越贴近 \(y=x\) 越好；标题 MAE/RMSE 与 `test_metrics.json` 一致。

测试集通常由**多个 clip** 的测试窗口组成，但**每个样本仍来自单一 clip**。

---

## 延伸阅读

- 原始数据处理：`raw-data-processing/README.md`
- 北京路侧收费技能说明：`skill_utils/parking_revenue_pricing/SKILL.md`

---

## 许可证与贡献

研究/课程用途为主；提交 PR 前请勿包含 API 密钥或大体积私有数据。
