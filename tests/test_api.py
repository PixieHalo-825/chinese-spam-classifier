"""FastAPI 推理服务接口测试。"""

from __future__ import annotations

from fastapi.testclient import TestClient

from spam_classifier.api import create_app
from spam_classifier.predictor import PredictionResult


class _FakeClassifier:
    def predict(self, text: str) -> PredictionResult:
        is_spam = any(kw in text for kw in ("中奖", "赌场", "刷单", "发票"))
        label_id = 1 if is_spam else 0
        label = "垃圾" if is_spam else "正常"
        probs = {"正常": 0.05, "垃圾": 0.95} if is_spam else {"正常": 0.96, "垃圾": 0.04}
        return PredictionResult(
            text=text,
            label_id=label_id,
            label=label,
            is_spam=is_spam,
            confidence=probs[label],
            probabilities=probs,
        )

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> list[PredictionResult]:
        return [self.predict(t) for t in texts]


def test_api_health_and_predict():
    app = create_app(classifier=_FakeClassifier())
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    resp_spam = client.post("/predict", json={"text": "澳门赌场上线啦"})
    assert resp_spam.status_code == 200
    data = resp_spam.json()
    assert data["is_spam"] is True
    assert data["label"] == "垃圾"
    assert data["confidence"] == 0.95

    resp_batch = client.post(
        "/predict/batch",
        json={"texts": ["今晚有空吃饭吗", "恭喜中奖500万"]},
    )
    assert resp_batch.status_code == 200
    batch_data = resp_batch.json()
    assert batch_data["count"] == 2
    assert batch_data["results"][0]["is_spam"] is False
    assert batch_data["results"][1]["is_spam"] is True


def test_api_validation_rejects_blank_text():
    app = create_app(classifier=_FakeClassifier())
    client = TestClient(app)

    assert client.post("/predict", json={"text": "   "}).status_code == 422
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422
    assert client.post("/predict/batch", json={"texts": ["正常文本", "  "]}).status_code == 422


def test_api_returns_503_when_model_missing(tmp_path):
    app = create_app(model_dir=tmp_path / "not_exists")
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False
        assert client.post("/predict", json={"text": "你好"}).status_code == 503


def test_api_web_ui_and_model_info(tmp_path):
    import json

    run_dir = tmp_path / "spam-bert"
    best_dir = run_dir / "best_model"
    best_dir.mkdir(parents=True)
    metrics_payload = {
        "train_samples": 96,
        "eval_samples": 24,
        "eval_metrics": {
            "eval_accuracy": 0.9583,
            "eval_precision": 0.9231,
            "eval_recall": 1.0,
            "eval_f1": 0.96,
        },
        "config": {"checkpoint": "bert-base-chinese"},
    }
    (run_dir / "eval_metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False),
        encoding="utf-8",
    )

    app = create_app(model_dir=best_dir, classifier=_FakeClassifier())
    client = TestClient(app)

    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers.get("content-type", "")
    assert "中文垃圾邮件智能分类系统" in page.text
    assert "/predict" in page.text

    info = client.get("/model-info")
    assert info.status_code == 200
    info_data = info.json()
    assert info_data["model_loaded"] is True
    assert info_data["checkpoint"] == "bert-base-chinese"
    assert info_data["train_samples"] == 96
    assert info_data["eval_samples"] == 24
    assert info_data["metrics"]["eval_accuracy"] == 0.9583

