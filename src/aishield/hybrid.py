import json, time
from . import llm, ml
from .preprocessing import Source, preprocess
from .rules import RuleDetector

WEIGHTS = {"rules": 0.3, "ml": 0.35, "llm": 0.35}
CONFIG = ml.MODEL_DIR / "hybrid.json"

def combine(scores, weights=WEIGHTS):
    live = {k: v for k, v in scores.items() if v is not None}
    total = sum(weights[k] for k in live)
    value = sum(weights[k] * v for k, v in live.items()) / total
    if live.get("rules", 0) >= 0.9:  # strong signature should not be averaged away
        value = max(value, 0.6)
    return value

def level(s):
    return "Low" if s < 0.3 else "Medium" if s < 0.5 else "High" if s < 0.75 else "Critical"

class Shield:
    def __init__(self, use_llm=True, model="logreg"):
        self.rules, self.model, self.use_llm = RuleDetector(), ml.load(model), use_llm
        self.threshold = json.loads(CONFIG.read_text())["threshold"] if CONFIG.exists() else 0.5

    def analyze(self, text, source=Source.USER):
        start = time.perf_counter()
        item = preprocess(text, source)
        rule_score, reasons = self.rules.detect(item)
        scores = {"rules": rule_score, "ml": ml.score(self.model, item) if self.model else None, "llm": None}
        note = "LLM disabled"
        if self.use_llm:
            scores["llm"], note = llm.detect(item)
        risk = combine(scores)
        return {"scores": scores, "risk": risk, "level": level(risk), "flagged": risk >= self.threshold,
                "reasons": reasons, "llm_note": note, "latency_ms": (time.perf_counter() - start) * 1000}
