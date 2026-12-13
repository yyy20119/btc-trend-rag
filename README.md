# BTC Trend RAG Advisor

基于 **Hybrid RAG（混合检索增强生成）** 的比特币历史价格走势匹配与投资建议工具。

通过将比特币近期的价格形态、技术指标与语义特征向量化，在全历史行情库中检索最相似的历史走势片段，统计这些历史相似阶段在后续 **+7天 / +14天 / +30天** 的真实涨跌幅与最大回撤，再结合大模型（或本地量化统计引擎）输出结构化的投资建议与走势对比图。

## 核心特性

- **多周期 K 线**：支持 `1d` / `4h` / `1h` / `15m`（缓存为 `data/BTCUSDT_{interval}.csv`，索引按周期隔离）。
- **实时历史行情拉取与缓存**：自动从 Binance 公开接口拉取 OHLCV（`1d` 失败时可回退 CryptoCompare）。`update` / `--refresh` 时按本地最后一根 K 线**增量补拉**并合并去重；无缓存时才全量拉取。
- **Hybrid RAG 混合检索**：
  - **定量形态向量**：Z-Score 标准化价格曲线 + 技术指标（MA20/50/200 偏离度、RSI14、MACD、布林带分位、波动率、量比）。
  - **DTW 形态重排**：使用动态时间规整（Dynamic Time Warping）精排走势几何相似度。
  - **语义文本检索**：默认本地中英文 TF-IDF；可切换为 LlamaIndex + 本地中文 Embedding（默认 `BAAI/bge-small-zh-v1.5`）。
  - **FAISS 粗排**（可选）：`IndexFlatIP` 加速形态 / 语义近邻候选召回；未安装时回退 numpy。
  - **时间去重（NMS）**：确保返回的 Top-K 历史走势来自不同的历史周期，而非相邻重叠的几天。
- **RAG 投资建议生成**：
  - 支持任意 OpenAI 兼容大模型（OpenAI / DeepSeek / 通义千问 / Ollama 等）。
  - **LlamaIndex** 负责本地语义 Embedding；**LangChain** 负责报告合成；**LangGraph** 负责 LLM / 量化兜底路由与重试。
  - 未配置 API Key 时自动使用内置的**量化统计模式**生成完整报告。
- **CLI + Streamlit Web 看板 + 走势叠加图**：一键生成当前走势与历史 Top-K 走势（含未来路径和中位预测曲线）的对比图。

## 项目结构

```text
btc-trend-rag/
├── main.py              # CLI 入口（update / analyze）
├── app.py               # Streamlit 交互式 Web 看板
├── requirements.txt
├── .env.example
├── src/
│   ├── config.py        # 环境变量与参数配置
│   ├── data_fetcher.py  # BTC 历史行情拉取与本地缓存
│   ├── features.py      # 技术指标计算、滑动窗口切片与后续收益统计
│   ├── rag_store.py     # Hybrid RAG 向量索引、FAISS 粗排、DTW 重排与 NMS 检索
│   ├── llama_layer.py   # LlamaIndex 语义 Embedding 适配层
│   ├── advisor.py       # RAG 上下文构建与 LangChain/量化投资建议生成
│   ├── agent_graph.py   # LangGraph 建议生成状态机
│   └── visualizer.py    # 历史相似走势对比图绘制
└── tests/
    └── test_pipeline.py # 端到端单元测试
```

## 快速开始

### 1. 创建虚拟环境并安装依赖

```bash
cd btc-trend-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置环境变量（可选）

如需启用大模型（LLM）深度分析，复制 `.env.example` 为 `.env` 并填入你的 API Key：

```bash
cp .env.example .env
```

> 不配置 API Key 也可以直接运行，系统会自动使用本地量化统计模式输出投资建议。

### 3. 运行 CLI

```bash
# 拉取最新 BTC 日线并构建 RAG 索引
python main.py update

# 检索与当前最相似的 Top-5 历史走势、生成投资建议并输出对比图
python main.py analyze --window 30 --top-k 5

# 使用 4 小时 / 1 小时 / 15 分钟 K 线
python main.py update --interval 4h
python main.py analyze --interval 1h --top-k 5
python main.py analyze --interval 15m --top-k 5
```

### 4. 启动交互式 Web 看板

```bash
streamlit run app.py
```

## 部署到 Streamlit Community Cloud

1. 将项目推送到 GitHub 公开仓库（`.env` 已在 `.gitignore` 中，不会被提交）。
2. 打开 [share.streamlit.io](https://share.streamlit.io)，选择仓库，入口文件填写 `app.py`。
3. 在 **Advanced settings → Secrets** 中按需配置（TOML 格式）：

   ```toml
   # 仅在确实需要 LLM 分析时配置；公开站点建议保持 ENABLE_LLM = false
   ENABLE_LLM = "false"
   OPENAI_API_KEY = "sk-..."
   OPENAI_BASE_URL = "https://api.openai.com/v1"
   OPENAI_MODEL = "gpt-4o-mini"
   ```

注意：Streamlit Cloud 的文件系统是临时的，应用重启后会重新拉取行情并重建索引，首次加载会比较慢。
如果 Binance 接口在部署地区不可用，会自动回退到 CryptoCompare。

## 运行测试

```bash
pytest -v
```

> **免责声明**：本项目仅用于量化研究与技术演示，历史走势相似不代表未来必然重演，所生成的任何分析均不构成投资建议。
