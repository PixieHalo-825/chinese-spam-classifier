# 中文垃圾邮件分类系统（HuggingFace Transformers + BERT）

基于 `HuggingFace Transformers`、`datasets`、`evaluate` 与 `PyTorch` 构建的中文短信/邮件/短文本 **正常 / 垃圾** 二分类微调与推理工程。支持从数据准备、批量 Tokenize、动态 Padding、BERT 微调评估到单条/批量推理、HuggingFace `pipeline` 封装以及 FastAPI 业务接口的完整闭环。

## 项目结构

```text
垃圾邮件分类/
├── data/
│   └── spam_dataset.csv         # 120 条均衡中文短信/邮件示例数据集（正常 60 / 垃圾 60）
├── src/spam_classifier/
│   ├── __init__.py              # 包导出（延迟加载重型 HF 模块）
│   ├── config.py                # 镜像/缓存配置、标签映射、TrainingConfig
│   ├── data.py                  # 数据加载校验、Dataset 划分、Tokenize、动态 Padding
│   ├── metrics.py               # evaluate("accuracy") + precision/recall/f1
│   ├── trainer.py               # BERT 微调训练与独立评估（兼容 v4/v5 API）
│   ├── predictor.py             # 原生 PyTorch 推理与 HF pipeline 封装
│   ├── api.py                   # FastAPI 推理服务与 Web UI 托管
│   └── web/
│       └── index.html           # 中文可视化网页界面（单条/批量检测、概率条、导出 CSV）
├── 启动垃圾邮件分类.bat          # Windows 双击一键启动脚本
├── scripts/
│   └── quickstart.py            # 对照参考脚本的精简 5 步快速上手版
├── tests/
│   ├── conftest.py              # 本地离线 tiny BERT fixture（无需联网即可测试）
│   ├── test_data.py             # 数据加载、划分、Tokenize 与动态 Padding 测试
│   ├── test_train_and_predict.py# 端到端训练、评估、推理与 pipeline 测试
│   └── test_api.py              # FastAPI 接口与参数校验测试
├── main.py                      # 统一 CLI（train / evaluate / predict / serve）
├── requirements.txt             # 运行依赖
├── requirements-dev.txt         # 开发测试依赖
├── .env.example                 # 环境变量示例
└── README.md
```

## 环境安装

推荐使用项目根目录下的虚拟环境（Python 3.10+）：

```powershell
# 1. 创建虚拟环境（若系统已装 PyTorch/Transformers，可加 --system-site-packages 复用）
python -m venv --system-site-packages .venv

# 2. 安装项目依赖
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install -r requirements-dev.txt
```

> 说明：如需启用 NVIDIA GPU 加速训练，请参考 PyTorch 官网安装对应 CUDA 版本的 `torch`，并在训练命令中可选加入 `--fp16`。项目代码会自动检测并使用 CUDA（若不可用则回退 CPU）。

## 数据格式

默认读取 `data/spam_dataset.csv`（UTF-8 编码，支持 `.csv`、`.json`、`.jsonl`），必填字段为 `text` 与 `label`：

- `0`（或 `"正常"`、`"正常邮件"`、`"ham"`）：正常文本
- `1`（或 `"垃圾"`、`"垃圾邮件"`、`"spam"`）：垃圾文本

```csv
text,label
今晚有空一起吃饭吗？,0
恭喜您获得500万大奖，点击链接领取,1
```

## 快速使用

### 0. 一键启动可视化中文网页界面（推荐）

直接双击项目根目录的 **[启动垃圾邮件分类.bat](启动垃圾邮件分类.bat)**：
- 自动检查虚拟环境 `.venv` 与微调模型（若尚无模型会自动先训练一版 `bert-base-chinese`）；
- 启动服务后自动打开浏览器访问 **http://127.0.0.1:8000**；
- 支持 **单条检测**（示例填充、概率可视化进度条、本次历史记录）与 **批量检测**（TXT/CSV 导入、统计汇总、结果筛选、导出 UTF-8 CSV）。

也可以通过命令行手动启动并自动打开浏览器：

```powershell
.\.venv\Scripts\python.exe main.py serve `
  --model-dir outputs/spam-bert-finetuned/best_model `
  --host 127.0.0.1 `
  --port 8000 `
  --open-browser
```

### 1. 微调训练（默认使用 `bert-base-chinese`）

```powershell
.\.venv\Scripts\python.exe main.py train `
  --checkpoint bert-base-chinese `
  --data data/spam_dataset.csv `
  --output-dir outputs/spam-bert-finetuned `
  --epochs 3 `
  --batch-size 8 `
  --lr 2e-5 `
  --max-length 128
```

训练完成后，最优模型与分词器将保存至 `outputs/spam-bert-finetuned/best_model`，训练与评估指标保存至 `outputs/spam-bert-finetuned/eval_metrics.json`。

### 2. 模型评估

```powershell
.\.venv\Scripts\python.exe main.py evaluate `
  --model-dir outputs/spam-bert-finetuned/best_model `
  --data data/spam_dataset.csv
```

### 3. 单条 / 批量推理

原生 PyTorch 推理（返回类别、是否垃圾、softmax 置信度及各类别概率）：

```powershell
.\.venv\Scripts\python.exe main.py predict `
  --model-dir outputs/spam-bert-finetuned/best_model `
  --texts "今晚有空一起吃饭吗？" "澳门首家线上赌场上线啦，注册即送888元"
```

也可以从文件批量读取（每行一条）或切换为 HuggingFace `pipeline` 推理：

```powershell
.\.venv\Scripts\python.exe main.py predict `
  --model-dir outputs/spam-bert-finetuned/best_model `
  --file samples.txt `
  --use-pipeline
```

### 4. 启动 FastAPI 推理服务

```powershell
.\.venv\Scripts\python.exe main.py serve `
  --model-dir outputs/spam-bert-finetuned/best_model `
  --host 127.0.0.1 `
  --port 8000
```

接口列表：
- `GET /`：中文可视化网页界面
- `GET /health`：健康检查与模型加载状态
- `GET /model-info`：当前模型信息与测试集评估指标
- `POST /predict`：单条预测，请求体 `{"text": "..."}`
- `POST /predict/batch`：批量预测，请求体 `{"texts": ["...", "..."]}`

交互式接口文档：`http://127.0.0.1:8000/docs`

### 5. 精简快速上手脚本

```powershell
.\.venv\Scripts\python.exe scripts/quickstart.py
```

## 运行测试

测试套件使用 `conftest.py` 生成的本地 tiny BERT 模型，**无需联网下载权重即可完整验证全流程**：

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## 相对参考脚本 `7-垃圾邮件分类器.py` 的主要改进

| 方面 | 参考脚本 | 本项目 |
| --- | --- | --- |
| 路径与环境 | 硬编码 `/root/autodl-tmp/models` | 跨平台相对路径 + 可配置 `HF_ENDPOINT` / `HF_HOME` |
| Transformers 兼容性 | 固定 `tokenizer=tokenizer`（v5 报错） | 动态兼容 `processing_class`（v5）与 `tokenizer`（v4），兼容 `eval_strategy` / `evaluation_strategy` |
| 数据集 | 6 条硬编码样本 | 120 条均衡中文示例 CSV，支持 CSV/JSON/JSONL、格式校验与分层划分 |
| 评估指标 | 仅 `evaluate("accuracy")` | `evaluate("accuracy")` + `precision`/`recall`/`f1`，且支持无网离线回退 |
| 模型保存 | 保存全部中间 checkpoint | `load_best_model_at_end=True`，自动保存最优模型与 `eval_metrics.json` |
| 推理能力 | 单条 `argmax`（重复 Step6） | 单条/批量推理 + `softmax` 置信度 + HF `pipeline` 封装 + FastAPI 服务 |
| 工程化 | 单一 notebook 导出脚本 | 模块化源码包 + 统一 CLI + 精简 `quickstart.py` + 离线 `pytest` 测试套件 |
