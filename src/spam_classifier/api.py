"""基于 FastAPI 的中文垃圾邮件分类推理服务。"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from .config import DEFAULT_OUTPUT_DIR
from .predictor import SpamClassifier

WEB_INDEX_PATH = Path(__file__).resolve().parent / "web" / "index.html"


def _load_eval_summary(model_dir: Path) -> dict[str, Any] | None:
    """读取与 best_model 同级的 eval_metrics.json（若存在）。"""
    report_path = model_dir.parent / "eval_metrics.json"
    if not report_path.exists():
        return None
    try:
        with report_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    raw_metrics = data.get("eval_metrics") or {}
    filtered_metrics = {
        key: raw_metrics[key]
        for key in ("eval_accuracy", "eval_precision", "eval_recall", "eval_f1")
        if key in raw_metrics
    }
    cfg = data.get("config") or {}
    return {
        "checkpoint": cfg.get("checkpoint"),
        "train_samples": data.get("train_samples"),
        "eval_samples": data.get("eval_samples"),
        "metrics": filtered_metrics or None,
    }


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="待分类的中文短信/邮件/短文本")

    @field_validator("text")
    @classmethod
    def strip_and_check_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text 不能为空白字符")
        return stripped


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=128, description="待批量分类的文本列表")

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for idx, item in enumerate(values):
            stripped = item.strip()
            if not stripped:
                raise ValueError(f"texts[{idx}] 不能为空白字符")
            cleaned.append(stripped)
        return cleaned


class PredictResponse(BaseModel):
    text: str
    label_id: int
    label: str
    is_spam: bool
    confidence: float
    probabilities: dict[str, float]


class BatchPredictResponse(BaseModel):
    count: int
    results: list[PredictResponse]


def create_app(
    model_dir: str | Path | None = None,
    classifier: SpamClassifier | None = None,
) -> FastAPI:
    """创建 FastAPI 推理应用。

    支持两种方式：
    1. 传入已初始化的 `classifier` 实例（便于单元测试或自定义生命周期）；
    2. 传入 `model_dir` 或通过环境变量 `SPAM_MODEL_DIR` 在启动时加载模型。
    """
    resolved_model_dir = (
        Path(model_dir)
        if model_dir is not None
        else Path(os.environ.get("SPAM_MODEL_DIR", str(DEFAULT_OUTPUT_DIR / "best_model")))
    )

    state: dict[str, Any] = {
        "classifier": classifier,
        "model_dir": str(resolved_model_dir),
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["classifier"] is None:
            if resolved_model_dir.exists():
                state["classifier"] = SpamClassifier(resolved_model_dir)
        yield

    app = FastAPI(
        title="中文垃圾邮件分类 API",
        description="基于 HuggingFace Transformers (BERT) 的中文短信/邮件/短文本二分类推理服务。",
        version="1.0.0",
        lifespan=lifespan,
    )

    def _get_classifier() -> SpamClassifier:
        clf = state["classifier"]
        if clf is None:
            raise HTTPException(
                status_code=503,
                detail=f"模型尚未加载或目录不存在：{state['model_dir']}。请先执行训练并指定有效模型目录。",
            )
        return clf

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        if not WEB_INDEX_PATH.exists():
            raise HTTPException(status_code=404, detail="前端页面文件不存在")
        return HTMLResponse(content=WEB_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        loaded = state["classifier"] is not None
        return {
            "status": "ok",
            "model_loaded": loaded,
            "model_dir": state["model_dir"],
        }

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        loaded = state["classifier"] is not None
        summary = _load_eval_summary(Path(state["model_dir"])) or {}
        checkpoint = summary.get("checkpoint")
        if not checkpoint and loaded:
            clf_cfg = getattr(getattr(state["classifier"], "model", None), "config", None)
            checkpoint = getattr(clf_cfg, "_name_or_path", None)
        return {
            "model_loaded": loaded,
            "model_dir": state["model_dir"],
            "checkpoint": checkpoint,
            "train_samples": summary.get("train_samples"),
            "eval_samples": summary.get("eval_samples"),
            "metrics": summary.get("metrics"),
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest) -> PredictResponse:
        clf = _get_classifier()
        result = clf.predict(payload.text)
        return PredictResponse(**result.to_dict())

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
        clf = _get_classifier()
        results = clf.predict_batch(payload.texts)
        return BatchPredictResponse(
            count=len(results),
            results=[PredictResponse(**item.to_dict()) for item in results],
        )

    return app
