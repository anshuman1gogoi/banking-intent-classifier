import numpy as np
import pytest
from app.logic import decide

ID2LABEL = {0: "card_arrival", 1: "card_delivery_estimate", 2: "lost_or_stolen_card"}


def test_top_intent_and_order():
    r = decide([[4.0, 1.0, 0.0]], ID2LABEL, temperature=1.0, threshold=0.5)[0]
    assert r["intent"] == "card_arrival"
    conf = [t["confidence"] for t in r["top_intents"]]
    assert conf == sorted(conf, reverse=True)
    assert len(r["top_intents"]) == 3


def test_probabilities_are_valid():
    r = decide([[2.0, 1.0, 0.5]], ID2LABEL, 1.0, 0.5)[0]
    assert 0 < r["confidence"] < 1
    assert sum(t["confidence"] for t in r["top_intents"]) == pytest.approx(1.0, abs=1e-3)


def test_higher_temperature_lowers_confidence_but_keeps_the_answer():
    a = decide([[3.0, 1.0, 0.0]], ID2LABEL, 1.0, 0.5)[0]
    b = decide([[3.0, 1.0, 0.0]], ID2LABEL, 2.0, 0.5)[0]
    assert b["confidence"] < a["confidence"]
    assert a["intent"] == b["intent"]


def test_review_flag_follows_threshold():
    sure = decide([[6.0, 0.0, 0.0]], ID2LABEL, 1.0, 0.9)[0]
    unsure = decide([[1.0, 0.9, 0.8]], ID2LABEL, 1.0, 0.9)[0]
    assert sure["needs_human_review"] is False
    assert unsure["needs_human_review"] is True


def test_accepts_one_dimensional_logits_and_batches():
    assert len(decide(np.array([1.0, 2.0, 3.0]), ID2LABEL, 1.0, 0.5)) == 1
    assert len(decide(np.zeros((5, 3)), ID2LABEL, 1.0, 0.5)) == 5


def test_rejects_non_positive_temperature():
    with pytest.raises(ValueError):
        decide([[1.0, 2.0, 3.0]], ID2LABEL, 0.0, 0.5)
