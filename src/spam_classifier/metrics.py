"""评估指标计算模块（evaluate accuracy + sklearn precision/recall/f1）。"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

logger = logging.getLogger(__name__)


def build_compute_metrics() -> Callable:
    """构造传给 HuggingFace Trainer 的 compute_metrics 函数。

    优先使用 evaluate.load('accuracy') 计算准确率；在无网络且本地无缓存时，
    记录警告并回退到 NumPy 准确率计算，保证离线测试与环境可用。
    """
    accuracy_metric = None
    try:
        import evaluate

        accuracy_metric = evaluate.load("accuracy")
    except Exception as exc:  # pragma: no cover - 仅在无网且无缓存时触发
        logger.warning(
            "无法加载 evaluate('accuracy')（%s），将回退到本地 NumPy 准确率计算。",
            exc,
        )

    def compute_metrics(eval_pred) -> dict[str, float]:
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)

        if accuracy_metric is not None:
            acc_result = accuracy_metric.compute(
                predictions=predictions,
                references=labels,
            )
            accuracy = float(acc_result["accuracy"])
        else:
            accuracy = float(np.mean(predictions == labels))

        precision, recall, f1, _ = precision_recall_fscore_support(
            labels,
            predictions,
            average="binary",
            zero_division=0,
        )

        return {
            "accuracy": accuracy,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

    return compute_metrics
