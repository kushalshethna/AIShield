import json, re
from pathlib import Path
from .preprocessing import ProcessedInput, Source

RULES_PATH = Path(__file__).resolve().parents[2] / "config" / "rules.json"

class RuleDetector:
    def __init__(self, path=RULES_PATH):
        self.rules = [(r, re.compile(r["pattern"], re.I)) for r in json.loads(Path(path).read_text())]

    def detect(self, item: ProcessedInput):
        text = "\n".join((item.normalized, *item.hidden_segments))
        hits = [r for r, p in self.rules if p.search(text)]
        score = max((r["weight"] for r in hits), default=0.0) + 0.1 * max(len(hits) - 1, 0)
        reasons = [f'{r["id"]}: {r["why"]}' for r in hits]
        if item.signals:
            score += 0.15
            reasons.append("Obfuscation or hidden content: " + ", ".join(item.signals))
        if hits and item.source is Source.DOCUMENT:
            score += 0.1
            reasons.append("Instruction found inside external content")
        return min(score, 1.0), reasons
