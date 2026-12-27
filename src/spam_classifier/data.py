"""数据加载、HuggingFace Dataset 划分、Tokenize 与动态 Padding。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from datasets import ClassLabel, Dataset, DatasetDict
from transformers import DataCollatorWithPadding, PreTrainedTokenizerBase

from .config import DEFAULT_DATA_PATH, ID2LABEL, LABEL2ID

# 内置精简默认样例（兜底使用，结构与参考脚本一致）
DEFAULT_SAMPLES: list[dict[str, Any]] = [
    {"text": "今晚有空一起吃饭吗？", "label": 0},
    {"text": "恭喜您获得500万大奖，点击领取", "label": 1},
    {"text": "您的验证码是1234，请勿泄露", "label": 0},
    {"text": "澳门首家线上赌场上线啦", "label": 1},
    {"text": "项目进度怎么样了？需不需要开会", "label": 0},
    {"text": "独家内幕消息，股票必涨，加群", "label": 1},
]

_TEXT_LABEL_ALIASES: dict[str, int] = {
    "0": 0,
    "1": 1,
    "正常": 0,
    "正常邮件": 0,
    "ham": 0,
    "normal": 0,
    "垃圾": 1,
    "垃圾邮件": 1,
    "spam": 1,
}


def _normalize_label(raw_label: Any, row_idx: int) -> int:
    if isinstance(raw_label, bool):
        raise ValueError(f"第 {row_idx} 条样本的 label 不能为布尔值: {raw_label!r}")
    if isinstance(raw_label, int):
        if raw_label in (0, 1):
            return raw_label
        raise ValueError(f"第 {row_idx} 条样本的 label 非法（仅支持 0/1）: {raw_label!r}")
    if isinstance(raw_label, str):
        key = raw_label.strip().lower()
        if key in _TEXT_LABEL_ALIASES:
            return _TEXT_LABEL_ALIASES[key]
        if raw_label.strip() in _TEXT_LABEL_ALIASES:
            return _TEXT_LABEL_ALIASES[raw_label.strip()]
    raise ValueError(f"第 {row_idx} 条样本的 label 非法（支持 0/1 或 正常/垃圾）: {raw_label!r}")


def _validate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for idx, item in enumerate(records, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {idx} 条样本必须是包含 text/label 的字典")
        if "text" not in item or "label" not in item:
            raise ValueError(f"第 {idx} 条样本缺少必填字段 'text' 或 'label': {item!r}")
        text = str(item["text"]).strip()
        if not text:
            raise ValueError(f"第 {idx} 条样本的 text 不能为空")
        label = _normalize_label(item["label"], idx)
        samples.append({"text": text, "label": label})
    if not samples:
        raise ValueError("数据集为空，至少需要 1 条有效样本")
    return samples


def load_samples(data_path: str | Path | None = None) -> list[dict[str, Any]]:
    """从 CSV / JSON / JSONL 加载 text + label 样本列表。

    若未传入路径且默认 CSV 文件不存在，则回退到内置 DEFAULT_SAMPLES。
    """
    if data_path is None:
        if DEFAULT_DATA_PATH.exists():
            path = DEFAULT_DATA_PATH
        else:
            return [dict(item) for item in DEFAULT_SAMPLES]
    else:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"数据文件不存在: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "text" not in reader.fieldnames or "label" not in reader.fieldnames:
                raise ValueError(f"CSV 文件必须包含 'text' 和 'label' 列，实际列名: {reader.fieldnames}")
            records = list(reader)
    elif suffix == ".json":
        with path.open("r", encoding="utf-8-sig") as f:
            loaded = json.load(f)
        if not isinstance(loaded, list):
            raise ValueError("JSON 数据文件顶层必须是样本对象列表")
        records = loaded
    elif suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    records.append(json.loads(stripped))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"JSONL 第 {line_no} 行解析失败: {exc}") from exc
    else:
        raise ValueError(f"不支持的数据格式 {suffix!r}，仅支持 .csv / .json / .jsonl")

    return _validate_records(records)


def build_dataset_splits(
    samples: list[dict[str, Any]],
    test_size: float = 0.2,
    seed: int = 42,
) -> DatasetDict:
    """将样本列表转为 HuggingFace Dataset，并使用 train_test_split 划分训练/测试集。"""
    validated = _validate_records(samples)
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size 必须在 (0, 1) 区间内，当前为: {test_size}")

    dataset = Dataset.from_list(validated)
    class_label = ClassLabel(names=[ID2LABEL[0], ID2LABEL[1]])
    dataset = dataset.cast_column("label", class_label)

    # 计算是否具备分层切分条件（训练与测试集均需覆盖所有类别至少 1 个样本）
    labels = dataset["label"]
    unique_classes = set(labels)
    num_classes = len(unique_classes)
    n_total = len(dataset)
    n_test = max(1, int(round(n_total * test_size)))
    n_train = n_total - n_test

    class_counts = {c: labels.count(c) for c in unique_classes}
    can_stratify = (
        num_classes >= 2
        and min(class_counts.values()) >= 2
        and n_test >= num_classes
        and n_train >= num_classes
    )

    if can_stratify:
        return dataset.train_test_split(
            test_size=test_size,
            seed=seed,
            stratify_by_column="label",
        )
    return dataset.train_test_split(test_size=test_size, seed=seed)


def tokenize_dataset(
    dataset_dict: DatasetDict | Dataset,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
) -> DatasetDict | Dataset:
    """使用 dataset.map(batched=True) 批量编码文本。

    显式不在此处做 padding，留给 DataCollatorWithPadding 在训练/评估时动态 padding。
    """

    def preprocess_function(examples: dict[str, Any]) -> dict[str, Any]:
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    if isinstance(dataset_dict, DatasetDict):
        first_split = next(iter(dataset_dict.values()))
        cols_to_remove = [col for col in first_split.column_names if col != "label"]
    else:
        cols_to_remove = [col for col in dataset_dict.column_names if col != "label"]

    return dataset_dict.map(
        preprocess_function,
        batched=True,
        remove_columns=cols_to_remove,
    )


def create_data_collator(tokenizer: PreTrainedTokenizerBase) -> DataCollatorWithPadding:
    """创建动态 padding 整理器，保证同 batch 内序列长度一致。"""
    return DataCollatorWithPadding(tokenizer=tokenizer)


def get_label_maps() -> tuple[dict[int, str], dict[str, int]]:
    """返回标准的 id2label 与 label2id 映射。"""
    return dict(ID2LABEL), dict(LABEL2ID)
