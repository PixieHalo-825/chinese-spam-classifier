"""单条/批量推理模块：支持原生 PyTorch 与 HuggingFace pipeline。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from .config import ID2LABEL, LABEL2ID, setup_hf_environment


@dataclass
class PredictionResult:
    """单条文本的垃圾邮件分类预测结果。"""

    text: str
    label_id: int
    label: str
    is_spam: bool
    confidence: float
    probabilities: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_id2label(raw_map: dict[Any, str] | None) -> dict[int, str]:
    if not raw_map:
        return dict(ID2LABEL)
    normalized: dict[int, str] = {}
    for k, v in raw_map.items():
        try:
            normalized[int(k)] = str(v)
        except (TypeError, ValueError):
            continue
    return normalized or dict(ID2LABEL)


def _resolve_device(device: str | int | None) -> str:
    import torch

    if device is None:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if isinstance(device, int):
        return f"cuda:{device}" if device >= 0 and torch.cuda.is_available() else "cpu"
    return str(device)


class SpamClassifier:
    """封装微调后的 BERT 分类模型与 tokenizer，提供单条和批量推理能力。"""

    def __init__(
        self,
        model_dir: str | Path,
        device: str | int | None = None,
        max_length: int = 128,
    ) -> None:
        setup_hf_environment()
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_dir = str(model_dir)
        self.max_length = max_length
        self.device = torch.device(_resolve_device(device))

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.to(self.device)
        self.model.eval()

        self.id2label = _normalize_id2label(getattr(self.model.config, "id2label", None))

    def predict(self, text: str) -> PredictionResult:
        """对单条文本进行分类预测。"""
        results = self.predict_batch([text], batch_size=1)
        return results[0]

    def predict_batch(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> list[PredictionResult]:
        """对文本列表批量编码并执行前向推理，返回类别与 softmax 置信度。"""
        if not texts:
            return []
        if batch_size <= 0:
            raise ValueError(f"batch_size 必须大于 0，当前为: {batch_size}")

        import torch

        text_list = [str(t) for t in texts]
        results: list[PredictionResult] = []

        for start in range(0, len(text_list), batch_size):
            batch_texts = text_list[start : start + batch_size]
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu().tolist()

            for text, row_probs in zip(batch_texts, probs):
                label_id = int(max(range(len(row_probs)), key=lambda i: row_probs[i]))
                label_name = self.id2label.get(label_id, ID2LABEL.get(label_id, str(label_id)))
                prob_dict = {
                    self.id2label.get(i, ID2LABEL.get(i, str(i))): round(float(p), 6)
                    for i, p in enumerate(row_probs)
                }
                results.append(
                    PredictionResult(
                        text=text,
                        label_id=label_id,
                        label=label_name,
                        is_spam=(label_id == 1),
                        confidence=round(float(row_probs[label_id]), 6),
                        probabilities=prob_dict,
                    )
                )

        return results


def build_hf_pipeline(
    model_dir: str | Path,
    device: str | int | None = None,
    max_length: int = 128,
):
    """构建 HuggingFace text-classification pipeline 供业务快速调用。"""
    setup_hf_environment()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    model_path = str(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    if device is None:
        pipe_device = 0 if torch.cuda.is_available() else -1
    elif isinstance(device, str):
        if device.startswith("cuda") and torch.cuda.is_available():
            pipe_device = 0
        else:
            pipe_device = -1
    else:
        pipe_device = device

    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=pipe_device,
        max_length=max_length,
    )


def _label_to_id(label_name: str, id2label: dict[int, str]) -> int:
    for idx, name in id2label.items():
        if name == label_name:
            return idx
    if label_name in LABEL2ID:
        return LABEL2ID[label_name]
    if label_name.upper().startswith("LABEL_"):
        return int(label_name.split("_", 1)[1])
    return 0


def predict_with_pipeline(
    hf_pipe,
    texts: str | Sequence[str],
) -> list[PredictionResult]:
    """使用 HF pipeline 推理，并统一转换为 PredictionResult 列表。"""
    is_single = isinstance(texts, str)
    text_list = [texts] if is_single else [str(t) for t in texts]
    if not text_list:
        return []

    raw_outputs = hf_pipe(text_list, top_k=None, truncation=True)
    # 兼容不同版本的返回结构：当传入单元素列表时可能是 list[list[dict]] 或 list[dict]
    if raw_outputs and isinstance(raw_outputs[0], dict):
        scores_per_text = [raw_outputs]
    else:
        scores_per_text = raw_outputs

    id2label = _normalize_id2label(getattr(getattr(hf_pipe, "model", None), "config", None) and hf_pipe.model.config.id2label)

    results: list[PredictionResult] = []
    for text, score_items in zip(text_list, scores_per_text):
        best_item = max(score_items, key=lambda x: float(x["score"]))
        label_name = str(best_item["label"])
        label_id = _label_to_id(label_name, id2label)
        display_label = id2label.get(label_id, label_name)
        prob_dict = {
            id2label.get(_label_to_id(str(item["label"]), id2label), str(item["label"])): round(
                float(item["score"]), 6
            )
            for item in score_items
        }
        results.append(
            PredictionResult(
                text=text,
                label_id=label_id,
                label=display_label,
                is_spam=(label_id == 1),
                confidence=round(float(best_item["score"]), 6),
                probabilities=prob_dict,
            )
        )

    return results
