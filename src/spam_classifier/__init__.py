"""中文垃圾邮件分类包。"""

from .config import (
    DEFAULT_CHECKPOINT,
    DEFAULT_DATA_PATH,
    DEFAULT_OUTPUT_DIR,
    ID2LABEL,
    LABEL2ID,
    TrainingConfig,
    setup_hf_environment,
)

__all__ = [
    "DEFAULT_CHECKPOINT",
    "DEFAULT_DATA_PATH",
    "DEFAULT_OUTPUT_DIR",
    "ID2LABEL",
    "LABEL2ID",
    "TrainingConfig",
    "SpamClassifier",
    "PredictionResult",
    "train_model",
    "evaluate_model",
    "build_hf_pipeline",
    "predict_with_pipeline",
    "create_app",
    "setup_hf_environment",
]


def __getattr__(name: str):
    """延迟导入重型模块，确保可在设置 HF_ENDPOINT 后再加载 transformers/datasets。"""
    if name in ("SpamClassifier", "PredictionResult", "build_hf_pipeline", "predict_with_pipeline"):
        from . import predictor

        return getattr(predictor, name)
    if name in ("train_model", "evaluate_model"):
        from . import trainer

        return getattr(trainer, name)
    if name == "create_app":
        from .api import create_app

        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
