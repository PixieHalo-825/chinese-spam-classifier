#!/usr/bin/env python
# coding: utf-8
"""中文垃圾邮件分类统一命令行入口。

示例：
    python main.py train --epochs 3 --batch-size 8
    python main.py evaluate --model-dir outputs/spam-bert-finetuned/best_model
    python main.py predict --model-dir outputs/spam-bert-finetuned/best_model --text "今晚有空一起吃饭吗？"
    python main.py serve --model-dir outputs/spam-bert-finetuned/best_model --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spam_classifier.config import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_DATA_PATH,
    DEFAULT_OUTPUT_DIR,
    TrainingConfig,
    setup_hf_environment,
)


def _cmd_train(args: argparse.Namespace) -> None:
    setup_hf_environment(hf_endpoint=args.hf_endpoint, hf_home=args.hf_home)
    from spam_classifier.trainer import train_model

    config = TrainingConfig(
        checkpoint=args.checkpoint,
        data_path=args.data,
        output_dir=args.output_dir,
        max_length=args.max_length,
        test_size=args.test_size,
        seed=args.seed,
        learning_rate=args.lr,
        train_batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_total_limit=args.save_total_limit,
        fp16=args.fp16,
        hf_endpoint=args.hf_endpoint,
        hf_home=args.hf_home,
    )
    report = train_model(config)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def _cmd_evaluate(args: argparse.Namespace) -> None:
    setup_hf_environment(hf_endpoint=args.hf_endpoint, hf_home=args.hf_home)
    from spam_classifier.trainer import evaluate_model

    report = evaluate_model(
        model_dir=args.model_dir,
        data_path=args.data,
        max_length=args.max_length,
        batch_size=args.batch_size,
        test_size=args.test_size,
        seed=args.seed,
        use_full_dataset=args.full_dataset,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


def _cmd_predict(args: argparse.Namespace) -> None:
    setup_hf_environment(hf_endpoint=args.hf_endpoint, hf_home=args.hf_home)
    from spam_classifier.predictor import (
        SpamClassifier,
        build_hf_pipeline,
        predict_with_pipeline,
    )

    texts: list[str] = []
    if args.text:
        texts.append(args.text)
    if args.texts:
        texts.extend(args.texts)
    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            raise FileNotFoundError(f"输入文本文件不存在: {file_path}")
        with file_path.open("r", encoding="utf-8-sig") as f:
            texts.extend(line.strip() for line in f if line.strip())

    if not texts:
        raise ValueError("请通过 --text、--texts 或 --file 提供至少一条待分类文本")

    if args.use_pipeline:
        hf_pipe = build_hf_pipeline(args.model_dir, max_length=args.max_length)
        results = predict_with_pipeline(hf_pipe, texts)
    else:
        classifier = SpamClassifier(args.model_dir, max_length=args.max_length)
        results = classifier.predict_batch(texts, batch_size=args.batch_size)

    output = [item.to_dict() for item in results]
    print(json.dumps(output, ensure_ascii=False, indent=2))


def _cmd_serve(args: argparse.Namespace) -> None:
    import os
    import socket
    import threading
    import time
    import webbrowser

    import uvicorn

    setup_hf_environment(hf_endpoint=args.hf_endpoint, hf_home=args.hf_home)
    os.environ["SPAM_MODEL_DIR"] = str(args.model_dir)

    from spam_classifier.api import create_app

    if args.open_browser:
        browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        url = f"http://{browser_host}:{args.port}"

        def _open_when_ready() -> None:
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                try:
                    with socket.create_connection((browser_host, args.port), timeout=0.5):
                        webbrowser.open(url)
                        return
                except OSError:
                    time.sleep(0.3)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    app = create_app(model_dir=args.model_dir)
    uvicorn.run(app, host=args.host, port=args.port)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="基于 HuggingFace Transformers (BERT) 的中文垃圾邮件分类工具",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = subparsers.add_parser("train", help="微调 BERT 垃圾邮件分类模型")
    p_train.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="预训练模型名或本地路径")
    p_train.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="训练数据文件 (.csv/.json/.jsonl)")
    p_train.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="训练输出与最优模型保存目录")
    p_train.add_argument("--epochs", type=float, default=3.0, help="训练轮数")
    p_train.add_argument("--batch-size", type=int, default=8, help="训练批大小")
    p_train.add_argument("--eval-batch-size", type=int, default=16, help="评估批大小")
    p_train.add_argument("--lr", type=float, default=2e-5, help="学习率")
    p_train.add_argument("--weight-decay", type=float, default=0.01, help="权重衰减")
    p_train.add_argument("--max-length", type=int, default=128, help="最大 Token 长度")
    p_train.add_argument("--test-size", type=float, default=0.2, help="测试集划分比例")
    p_train.add_argument("--seed", type=int, default=42, help="随机种子")
    p_train.add_argument("--logging-steps", type=int, default=10, help="日志输出步数间隔")
    p_train.add_argument("--save-total-limit", type=int, default=2, help="最多保留检查点数量")
    p_train.add_argument("--fp16", action="store_true", help="启用 FP16 混合精度训练（需 GPU）")
    p_train.add_argument("--hf-endpoint", default=None, help="自定义 HuggingFace 镜像地址")
    p_train.add_argument("--hf-home", default=None, help="自定义 HuggingFace 缓存目录")
    p_train.set_defaults(func=_cmd_train)

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="评估已微调的分类模型")
    p_eval.add_argument("--model-dir", required=True, help="微调模型目录")
    p_eval.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="评估数据文件 (.csv/.json/.jsonl)")
    p_eval.add_argument("--max-length", type=int, default=128, help="最大 Token 长度")
    p_eval.add_argument("--batch-size", type=int, default=16, help="评估批大小")
    p_eval.add_argument("--test-size", type=float, default=0.2, help="测试集划分比例")
    p_eval.add_argument("--seed", type=int, default=42, help="随机种子")
    p_eval.add_argument("--full-dataset", action="store_true", help="在整份数据文件上评估（默认仅测试集）")
    p_eval.add_argument("--hf-endpoint", default=None, help="自定义 HuggingFace 镜像地址")
    p_eval.add_argument("--hf-home", default=None, help="自定义 HuggingFace 缓存目录")
    p_eval.set_defaults(func=_cmd_evaluate)

    # predict
    p_pred = subparsers.add_parser("predict", help="使用微调模型执行单条或批量推理")
    p_pred.add_argument("--model-dir", required=True, help="微调模型目录")
    p_pred.add_argument("--text", default=None, help="单条待预测文本")
    p_pred.add_argument("--texts", nargs="+", default=None, help="多条待预测文本")
    p_pred.add_argument("--file", default=None, help="每行一条文本的文件路径")
    p_pred.add_argument("--max-length", type=int, default=128, help="最大 Token 长度")
    p_pred.add_argument("--batch-size", type=int, default=32, help="批量推理批大小")
    p_pred.add_argument("--use-pipeline", action="store_true", help="使用 HuggingFace pipeline 推理")
    p_pred.add_argument("--hf-endpoint", default=None, help="自定义 HuggingFace 镜像地址")
    p_pred.add_argument("--hf-home", default=None, help="自定义 HuggingFace 缓存目录")
    p_pred.set_defaults(func=_cmd_predict)

    # serve
    p_serve = subparsers.add_parser("serve", help="启动 FastAPI 推理 API 服务")
    p_serve.add_argument(
        "--model-dir",
        default=str(DEFAULT_OUTPUT_DIR / "best_model"),
        help="微调模型目录",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="监听地址")
    p_serve.add_argument("--port", type=int, default=8000, help="监听端口")
    p_serve.add_argument("--open-browser", action="store_true", help="服务就绪后自动打开浏览器")
    p_serve.add_argument("--hf-endpoint", default=None, help="自定义 HuggingFace 镜像地址")
    p_serve.add_argument("--hf-home", default=None, help="自定义 HuggingFace 缓存目录")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
