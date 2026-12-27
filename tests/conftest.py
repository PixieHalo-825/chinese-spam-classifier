"""pytest 共享 fixture：离线构建本地 tiny BERT 模型与中文词表。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@pytest.fixture(scope="session")
def tiny_bert_dir(tmp_path_factory) -> Path:
    """在临时目录创建一个真实的 2 层 tiny BERT + 中文 BertTokenizer checkpoint。"""
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    model_dir = tmp_path_factory.mktemp("tiny_bert_checkpoint")

    # 覆盖测试文本中常见汉字、数字、标点与特殊 token
    special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    chars = list(
        "今晩晚有空一起吃饭吗恭喜您获得万大奖点击链接领取验证码是请勿泄露"
        "澳门首家线上赌场啦项目进度怎么样了需不需要开会独家内幕消息股票必涨加群"
        "顺丰快递丰巢柜取件码周报银行账单还款通知面试兼职刷单发票贷款中奖钓鱼"
        "你好谢谢明天今天周末下午上午晚上老师同学朋友医院学校高铁飞机密码账号"
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "，。！？；：、（）【】《》“”‘’,.!?;:-_/@#$%&"
    )
    seen = set(special_tokens)
    vocab_tokens = list(special_tokens)
    for ch in chars:
        if ch not in seen:
            seen.add(ch)
            vocab_tokens.append(ch)

    vocab_path = model_dir / "vocab.txt"
    vocab_path.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")

    tokenizer = BertTokenizer(vocab_file=str(vocab_path))
    tokenizer.save_pretrained(str(model_dir))

    config = BertConfig(
        vocab_size=len(vocab_tokens),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=128,
        num_labels=2,
        id2label={0: "正常", 1: "垃圾"},
        label2id={"正常": 0, "垃圾": 1},
    )
    model = BertForSequenceClassification(config)
    model.save_pretrained(str(model_dir))

    return model_dir


@pytest.fixture()
def mini_dataset_path(tmp_path: Path) -> Path:
    """创建用于快速训练测试的小型均衡 JSONL 数据集（16 条）。"""
    import json

    samples = [
        {"text": "今晚有空一起吃饭吗？", "label": 0},
        {"text": "您的验证码是1234，请勿泄露", "label": 0},
        {"text": "项目进度怎么样了？需要开会吗", "label": 0},
        {"text": "周报已发你邮箱，请查收", "label": 0},
        {"text": "顺丰快递已放入丰巢柜，取件码5678", "label": 0},
        {"text": "明天上午十点需求评审会", "label": 0},
        {"text": "周末一起去爬山吗？", "label": 0},
        {"text": "你好，请问下午方便面试吗？", "label": 0},
        {"text": "恭喜您获得500万大奖，点击领取", "label": 1},
        {"text": "澳门首家线上赌场上线啦", "label": 1},
        {"text": "独家内幕消息，股票必涨，加群", "label": 1},
        {"text": "兼职刷单日赚500元，工资秒结", "label": 1},
        {"text": "专业代开发票，低税点验真付款", "label": 1},
        {"text": "无需抵押秒批20万贷款，点击提现", "label": 1},
        {"text": "点击链接领取500万现金红包大奖", "label": 1},
        {"text": "线上赌场注册即送888元体验金", "label": 1},
    ]
    path = tmp_path / "mini_spam.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for item in samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return path
