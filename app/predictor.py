"""Loads the fine-tuned model and predicts. torch/transformers are imported only here,
so the rest of the app (and the tests) work without them."""
from app.logic import decide


class TransformersPredictor:
    def __init__(self, model_id, temperature, threshold, max_length=128):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)   # a local folder or a Hugging Face Hub id
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.temperature = temperature
        self.threshold = threshold
        self.max_length = max_length

    def predict(self, texts):
        enc = self.tokenizer(texts, truncation=True, max_length=self.max_length,
                             padding=True, return_tensors="pt")
        with self._torch.no_grad():
            logits = self.model(**enc).logits.numpy()
        return decide(logits, self.id2label, self.temperature, self.threshold)
