"""项目配置与 HuggingFace 运行环境初始化。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ID2LABEL: dict[int, str] = {0: "正常", 1: "垃圾"}
LABEL2ID: dict[str, int] = {"正常": 0, "垃圾": 1}

DEFAULT_CHECKPOINT = "bert-base-chinese"
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "spam_dataset.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "spam-bert-finetuned"
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"


def setup_hf_environment(
    hf_endpoint: str | None = None,
    hf_home: str | None = None,
) -> None:
    """在导入 transformers/datasets/evaluate 之前配置 HuggingFace 镜像与缓存路径。"""
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    else:
        os.environ.setdefault("HF_ENDPOINT", DEFAULT_HF_ENDPOINT)

    if hf_home:
        os.environ["HF_HOME"] = hf_home


@dataclass
class TrainingConfig:
    """BERT 垃圾邮件分类微调配置。"""

    checkpoint: str = DEFAULT_CHECKPOINT
    data_path: str | Path | None = DEFAULT_DATA_PATH
    output_dir: str | Path = DEFAULT_OUTPUT_DIR
    max_length: int = 128
    test_size: float = 0.2
    seed: int = 42
    learning_rate: float = 2e-5
    train_batch_size: int = 8
    eval_batch_size: int = 16
    num_train_epochs: float = 3.0
    weight_decay: float = 0.01
    logging_steps: int = 10
    save_total_limit: int = 2
    fp16: bool = False
    hf_endpoint: str | None = None
    hf_home: str | None = None
