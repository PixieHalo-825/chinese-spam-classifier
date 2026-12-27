#!/usr/bin/env python
# coding: utf-8
"""精简 5 步快速上手脚本（对照参考文件 7-垃圾邮件分类器.py 升级版）。

主要升级：
1. 移除硬编码 Linux 路径 /root/autodl-tmp/models，改为跨平台相对路径 outputs/quickstart-bert；
2. 兼容 transformers v5（processing_class）与 v4（tokenizer）；
3. 修复原脚本重复 Step6，增加 softmax 置信度与批量推理示例；
4. 增加 load_best_model_at_end、id2label/label2id 语义标签与离线准确率回退。
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path

# 必须在导入 transformers / datasets / evaluate 之前设置镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def main() -> None:
    # ===== Step 1: 准备数据并划分训练/测试集 =====
    data = [
        {"text": "今晚有空一起吃饭吗？", "label": 0},
        {"text": "恭喜您获得500万大奖，点击领取", "label": 1},
        {"text": "您的验证码是1234，请勿泄露", "label": 0},
        {"text": "澳门首家线上赌场上线啦", "label": 1},
        {"text": "项目进度怎么样了？需不需要开会", "label": 0},
        {"text": "独家内幕消息，股票必涨，加群", "label": 1},
        {"text": "您的顺丰快递已放入丰巢柜，取件码8291", "label": 0},
        {"text": "居家兼职刷单日赚800，工资秒结加微信", "label": 1},
        {"text": "明天上午九点的需求评审会改到三楼会议室", "label": 0},
        {"text": "无需抵押秒批20万贷款，低息立即提现", "label": 1},
    ]
    dataset = Dataset.from_list(data).train_test_split(test_size=0.2, seed=42)

    # ===== Step 2: 数据预处理 (Map & Tokenize) =====
    checkpoint = "bert-base-chinese"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    def preprocess_function(examples):
        # truncation=True 截断超长文本；padding=False 留给 DataCollator 动态补齐
        return tokenizer(examples["text"], truncation=True, max_length=128)

    tokenized_datasets = dataset.map(preprocess_function, batched=True, remove_columns=["text"])

    # ===== Step 3: DataCollator 与模型加载 =====
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    id2label = {0: "正常", 1: "垃圾"}
    label2id = {"正常": 0, "垃圾": 1}

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=2,
        id2label=id2label,
        label2id=label2id,
    )

    # ===== Step 4: 配置参数并开始训练 =====
    try:
        import evaluate

        metric = evaluate.load("accuracy")
    except Exception:
        metric = None

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        if metric is not None:
            return metric.compute(predictions=predictions, references=labels)
        return {"accuracy": float(np.mean(predictions == labels))}

    output_dir = Path("outputs/quickstart-bert")
    training_args_kwargs = {
        "output_dir": str(output_dir),
        "save_strategy": "epoch",
        "learning_rate": 2e-5,
        "per_device_train_batch_size": 4,
        "num_train_epochs": 3,
        "weight_decay": 0.01,
        "logging_steps": 5,
        "report_to": "none",
        "load_best_model_at_end": True,
        "metric_for_best_model": "accuracy",
    }
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in ta_params:
        training_args_kwargs["eval_strategy"] = "epoch"
    else:
        training_args_kwargs["evaluation_strategy"] = "epoch"

    training_args = TrainingArguments(**training_args_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_datasets["train"],
        "eval_dataset": tokenized_datasets["test"],
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
    }
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    trainer.train()
    eval_result = trainer.evaluate()
    print("评估结果:", eval_result)

    # 保存最优模型
    best_dir = output_dir / "best_model"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    # ===== Step 5: 模型推理 (单条/批量 + softmax 置信度) =====
    texts = [
        "澳门线上赌场，特价酬宾，注册送888",
        "明天上午十点开会同步项目进度，记得带电脑",
    ]
    model.eval()
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)

    for text, prob in zip(texts, probs):
        pred_id = int(prob.argmax().item())
        conf = float(prob[pred_id].item())
        print(f"输入文本: {text}")
        print(f"预测类别: {id2label[pred_id]}邮件 | 置信度: {conf:.4f}")


if __name__ == "__main__":
    main()
