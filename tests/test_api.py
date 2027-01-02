import numpy as np
from fastapi.testclient import TestClient
from app.logic import decide
from app.main import create_app

ID2LABEL = {0: "card_arrival", 1: "card_delivery_estimate", 2: "lost_or_stolen_card"}


class FakePredictor:
    """Stands in for the real model so the tests are fast and need no torch."""
    def __init__(self, logits=(6.0, 0.5, 0.2), threshold=0.9, temperature=1.0):
        self.logits, self.threshold, self.temperature = logits, threshold, temperature

    def predict(self, texts):
        return decide(np.tile(self.logits, (len(texts), 1)), ID2LABEL, self.temperature, self.threshold)


def client(**kw):
    return TestClient(create_app(FakePredictor(**kw)))


def test_health():
    with client() as c:
        r = c.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_expected_fields():
    with client() as c:
        r = c.post("/predict", json={"text": "My card has not arrived"})
    body = r.json()
    assert r.status_code == 200
    assert body["intent"] == "card_arrival"
    assert set(body) == {"intent", "confidence", "needs_human_review", "top_intents"}
    assert body["needs_human_review"] is False


def test_low_confidence_is_flagged_for_a_human():
    with client(logits=(1.0, 0.9, 0.8)) as c:
        body = c.post("/predict", json={"text": "hello"}).json()
    assert body["needs_human_review"] is True


def test_bad_input_is_rejected():
    with client() as c:
        assert c.post("/predict", json={"text": ""}).status_code == 422
        assert c.post("/predict", json={"text": "   "}).status_code == 422
        assert c.post("/predict", json={"text": "x" * 1001}).status_code == 422
        assert c.post("/predict", json={}).status_code == 422
        assert c.post("/predict", json={"text": 123}).status_code == 422


def test_batch():
    with client() as c:
        ok = c.post("/predict/batch", json={"texts": ["a", "b", "c"]})
        assert ok.status_code == 200
        assert len(ok.json()["predictions"]) == 3
        assert c.post("/predict/batch", json={"texts": []}).status_code == 422
        assert c.post("/predict/batch", json={"texts": ["a"] * 65}).status_code == 422


def test_returns_503_when_no_model_is_loaded():
    c = TestClient(create_app())          # not entered as a context manager, so no model is loaded
    assert c.post("/predict", json={"text": "hi"}).status_code == 503
    assert c.get("/health").json()["model_loaded"] is False
