"""BERT 垃圾邮件分类微调与评估模块。"""

from __future__ import annotations

import inspect
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import ID2LABEL, LABEL2ID, TrainingConfig, setup_hf_environment


def _build_training_args(config: TrainingConfig, output_dir: Path):
    from transformers import TrainingArguments

    params = inspect.signature(TrainingArguments.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "save_strategy": "epoch",
        "learning_rate": config.learning_rate,
        "per_device_train_batch_size": config.train_batch_size,
        "per_device_eval_batch_size": config.eval_batch_size,
        "num_train_epochs": config.num_train_epochs,
        "weight_decay": config.weight_decay,
        "logging_steps": config.logging_steps,
        "save_total_limit": config.save_total_limit,
        "load_best_model_at_end": True,
        "metric_for_best_model": "accuracy",
        "greater_is_better": True,
        "report_to": "none",
        "seed": config.seed,
        "fp16": config.fp16,
    }
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    return TrainingArguments(**kwargs)


def _build_trainer(
    model,
    args,
    train_dataset,
    eval_dataset,
    tokenizer,
    data_collator,
    compute_metrics,
):
    from transformers import Trainer

    params = inspect.signature(Trainer.__init__).parameters
    kwargs: dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
    }
    if "processing_class" in params:
        # transformers v5+ 使用 processing_class 取代 tokenizer
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in params:
        # 兼容 transformers v4
        kwargs["tokenizer"] = tokenizer

    return Trainer(**kwargs)


def train_model(config: TrainingConfig) -> dict[str, Any]:
    """执行完整微调流程：加载数据 -> Tokenize -> 动态 Padding -> Trainer 训练 -> 保存最优模型。"""
    setup_hf_environment(hf_endpoint=config.hf_endpoint, hf_home=config.hf_home)

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from .data import build_dataset_splits, create_data_collator, load_samples, tokenize_dataset
    from .metrics import build_compute_metrics

    output_dir = Path(config.output_dir)
    best_model_dir = output_dir / "best_model"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载数据并划分训练/测试集
    samples = load_samples(config.data_path)
    raw_datasets = build_dataset_splits(samples, test_size=config.test_size, seed=config.seed)

    # 2. 加载分词器并批量 Tokenize（不在 map 中静态 padding）
    tokenizer = AutoTokenizer.from_pretrained(config.checkpoint)
    tokenized_datasets = tokenize_dataset(raw_datasets, tokenizer, max_length=config.max_length)
    data_collator = create_data_collator(tokenizer)

    # 3. 加载带二分类头的预训练模型
    model = AutoModelForSequenceClassification.from_pretrained(
        config.checkpoint,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # 4. 配置训练参数与评估指标
    training_args = _build_training_args(config, output_dir)
    compute_metrics = build_compute_metrics()

    trainer = _build_trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # 5. 执行训练与最终评估
    train_output = trainer.train()
    eval_metrics = trainer.evaluate()

    # 6. 保存最优模型、tokenizer 与评估报告
    best_model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))

    serializable_config = asdict(config)
    serializable_config["data_path"] = str(config.data_path) if config.data_path is not None else None
    serializable_config["output_dir"] = str(config.output_dir)

    report: dict[str, Any] = {
        "best_model_dir": str(best_model_dir),
        "train_samples": len(raw_datasets["train"]),
        "eval_samples": len(raw_datasets["test"]),
        "train_metrics": train_output.metrics,
        "eval_metrics": eval_metrics,
        "config": serializable_config,
    }

    report_path = output_dir / "eval_metrics.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def evaluate_model(
    model_dir: str | Path,
    data_path: str | Path | None = None,
    max_length: int = 128,
    batch_size: int = 16,
    test_size: float = 0.2,
    seed: int = 42,
    use_full_dataset: bool = False,
) -> dict[str, Any]:
    """加载已微调模型，在测试集或完整数据集上执行评估。"""
    setup_hf_environment()

    import tempfile

    from datasets import ClassLabel, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    from .data import create_data_collator, load_samples, tokenize_dataset
    from .metrics import build_compute_metrics

    model_path = Path(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"模型目录不存在: {model_path}")

    samples = load_samples(data_path)
    if use_full_dataset:
        eval_raw = Dataset.from_list(samples).cast_column(
            "label",
            ClassLabel(names=[ID2LABEL[0], ID2LABEL[1]]),
        )
    else:
        from .data import build_dataset_splits

        eval_raw = build_dataset_splits(samples, test_size=test_size, seed=seed)["test"]

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    tokenized_eval = tokenize_dataset(eval_raw, tokenizer, max_length=max_length)
    data_collator = create_data_collator(tokenizer)
    compute_metrics = build_compute_metrics()

    with tempfile.TemporaryDirectory() as tmp_dir:
        args = TrainingArguments(
            output_dir=tmp_dir,
            per_device_eval_batch_size=batch_size,
            report_to="none",
        )
        trainer_params = inspect.signature(Trainer.__init__).parameters
        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "args": args,
            "eval_dataset": tokenized_eval,
            "data_collator": data_collator,
            "compute_metrics": compute_metrics,
        }
        if "processing_class" in trainer_params:
            trainer_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in trainer_params:
            trainer_kwargs["tokenizer"] = tokenizer

        trainer = Trainer(**trainer_kwargs)
        metrics = trainer.evaluate()

    return {
        "model_dir": str(model_path),
        "eval_samples": len(eval_raw),
        "use_full_dataset": use_full_dataset,
        "eval_metrics": metrics,
    }
