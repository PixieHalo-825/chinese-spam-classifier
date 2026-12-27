"""使用本地 tiny BERT 进行端到端微调、评估、推理与 pipeline 测试。"""

from __future__ import annotations

import json
from pathlib import Path

from spam_classifier.config import TrainingConfig
from spam_classifier.predictor import (
    SpamClassifier,
    build_hf_pipeline,
    predict_with_pipeline,
)
from spam_classifier.trainer import evaluate_model, train_model


def test_end_to_end_train_eval_predict_and_pipeline(
    tiny_bert_dir: Path,
    mini_dataset_path: Path,
    tmp_path: Path,
):
    output_dir = tmp_path / "run_output"
    config = TrainingConfig(
        checkpoint=str(tiny_bert_dir),
        data_path=mini_dataset_path,
        output_dir=output_dir,
        max_length=32,
        test_size=0.25,
        seed=42,
        learning_rate=5e-4,
        train_batch_size=4,
        eval_batch_size=4,
        num_train_epochs=2,
        logging_steps=2,
    )

    report = train_model(config)
    best_model_dir = Path(report["best_model_dir"])
    metrics_file = output_dir / "eval_metrics.json"

    assert best_model_dir.exists()
    assert (best_model_dir / "config.json").exists()
    assert metrics_file.exists()

    saved_report = json.loads(metrics_file.read_text(encoding="utf-8"))
    for key in ("eval_accuracy", "eval_precision", "eval_recall", "eval_f1"):
        assert key in saved_report["eval_metrics"]

    # 独立评估
    eval_report = evaluate_model(
        model_dir=best_model_dir,
        data_path=mini_dataset_path,
        max_length=32,
        batch_size=4,
        test_size=0.25,
        seed=42,
    )
    assert eval_report["eval_samples"] == 4
    assert "eval_accuracy" in eval_report["eval_metrics"]

    # 原生 PyTorch 单条与批量推理
    classifier = SpamClassifier(best_model_dir, max_length=32)
    single = classifier.predict("今晚有空一起吃饭吗？")
    assert single.label_id in (0, 1)
    assert single.label in ("正常", "垃圾")
    assert single.is_spam == (single.label_id == 1)
    assert 0.0 <= single.confidence <= 1.0
    assert abs(sum(single.probabilities.values()) - 1.0) < 1e-4

    batch = classifier.predict_batch(["恭喜您获得500万大奖", "您的验证码是1234"])
    assert len(batch) == 2
    assert classifier.predict_batch([]) == []

    # HuggingFace pipeline 推理
    hf_pipe = build_hf_pipeline(best_model_dir, max_length=32)
    pipe_results = predict_with_pipeline(
        hf_pipe,
        ["澳门首家线上赌场上线啦", "明天上午开会"],
    )
    assert len(pipe_results) == 2
    for res in pipe_results:
        assert res.label_id in (0, 1)
        assert res.label in ("正常", "垃圾")
        assert 0.0 <= res.confidence <= 1.0
        assert abs(sum(res.probabilities.values()) - 1.0) < 1e-4
