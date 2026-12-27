"""数据加载、划分、Tokenize 与 DataCollator 动态 Padding 单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from spam_classifier.data import (
    build_dataset_splits,
    create_data_collator,
    load_samples,
    tokenize_dataset,
)


def test_load_default_csv_dataset_balanced():
    samples = load_samples()
    assert len(samples) == 120
    zeros = sum(1 for s in samples if s["label"] == 0)
    ones = sum(1 for s in samples if s["label"] == 1)
    assert zeros == 60
    assert ones == 60
    assert all(isinstance(s["text"], str) and s["text"] for s in samples)
    assert len({s["text"] for s in samples}) == 120


def test_load_jsonl_and_text_labels(tmp_path: Path):
    path = tmp_path / "sample.jsonl"
    rows = [
        {"text": "明天开会同步进度", "label": "正常"},
        {"text": "恭喜中奖500万点击领取", "label": "垃圾"},
        {"text": "您的验证码是8888", "label": 0},
        {"text": "澳门赌场上线啦", "label": 1},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    samples = load_samples(path)
    assert [s["label"] for s in samples] == [0, 1, 0, 1]


def test_load_invalid_label_raises(tmp_path: Path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"text": "测试文本", "label": 2}], ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="label"):
        load_samples(path)


def test_build_dataset_splits_stratified():
    samples = load_samples()
    splits = build_dataset_splits(samples, test_size=0.2, seed=42)
    assert set(splits.keys()) == {"train", "test"}
    assert len(splits["train"]) == 96
    assert len(splits["test"]) == 24
    # 分层抽样下测试集应保持 1:1 均衡
    test_labels = list(splits["test"]["label"])
    assert test_labels.count(0) == 12
    assert test_labels.count(1) == 12


def test_tokenize_truncation_and_dynamic_padding(tiny_bert_dir: Path):
    tokenizer = AutoTokenizer.from_pretrained(str(tiny_bert_dir))
    samples = [
        {"text": "你好", "label": 0},
        {"text": "你好吗今天", "label": 0},
        {"text": "恭喜您获得500万大奖" * 10, "label": 1},
        {"text": "澳门首家线上赌场上线啦，注册即送888元体验金", "label": 1},
    ]
    splits = build_dataset_splits(samples, test_size=0.5, seed=42)
    tokenized = tokenize_dataset(splits, tokenizer, max_length=24)

    all_rows = list(tokenized["train"]) + list(tokenized["test"])
    assert "text" not in tokenized["train"].column_names
    assert "input_ids" in tokenized["train"].column_names
    # 截断生效且没有静态 padding 到同一长度
    lengths = [len(row["input_ids"]) for row in all_rows]
    assert max(lengths) <= 24
    assert len(set(lengths)) > 1

    # 动态 padding：同一 batch 内长度一致，不同长度样本组成的两个 batch 长度不同
    collator = create_data_collator(tokenizer)
    sorted_rows = sorted(all_rows, key=lambda r: len(r["input_ids"]))
    short_batch = collator(sorted_rows[:2])
    long_batch = collator(sorted_rows[-2:])

    assert short_batch["input_ids"].shape[0] == 2
    assert long_batch["input_ids"].shape[0] == 2
    assert short_batch["input_ids"].shape[1] < long_batch["input_ids"].shape[1]
    assert short_batch["attention_mask"].shape == short_batch["input_ids"].shape
    assert long_batch["attention_mask"].shape == long_batch["input_ids"].shape
