"""Train, tune on validation, and report on held-out data: python -m aishield.evaluate [--llm]"""
import argparse, json, time
from pathlib import Path
import joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from . import data, hybrid, llm, ml
from .preprocessing import Source, preprocess
from .rules import RuleDetector

ROOT = Path(__file__).resolve().parents[2]

def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    div = lambda a, b: float(a / b) if b else 0.0
    p, r = div(tp, tp + fp), div(tp, tp + fn)
    return {"accuracy": div(tp + tn, len(y)), "precision": p, "recall": r, "f1": div(2 * p * r, p + r),
            "fpr": div(fp, fp + tn), "fnr": div(fn, fn + tp), "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}

def f1_interval(y, pred, n=1000):
    y, pred, rng = np.array(y), np.array(pred), np.random.default_rng(42)
    values = [f1_score(y[i], pred[i], zero_division=0) for i in rng.integers(0, len(y), (n, len(y)))]
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]

def timed(fn, items):
    out, ms = [], []
    for x in items:
        t = time.perf_counter(); out.append(fn(x)); ms.append((time.perf_counter() - t) * 1000)
    return out, float(np.median(ms))

def best_threshold(y, scores):
    grid = np.arange(0.2, 0.81, 0.05)
    return float(max(grid, key=lambda t: f1_score(y, np.array(scores) >= t, zero_division=0)))

def run(use_llm=False):
    train, val, test = data.load_splits()
    ml.MODEL_DIR.mkdir(exist_ok=True); (ROOT / "reports").mkdir(exist_ok=True)
    rules = RuleDetector()
    detectors = {"rules": lambda x: rules.detect(x)[0]}
    for name in ("logreg", "forest"):
        model = ml.build(name).fit([preprocess(t[:20000]).normalized for t in train.text], train.label)
        joblib.dump(model, ml.MODEL_DIR / f"{name}.joblib")
        detectors[name] = lambda x, m=model: ml.score(m, x)
    detectors["hybrid"] = lambda x: hybrid.combine(
        {"rules": detectors["rules"](x), "ml": detectors["logreg"](x)})
    if use_llm:
        def ask(x):
            s, note = llm.detect(x)
            if s is None:
                raise SystemExit(f"LLM evaluation stopped: {note}")
            return s
        detectors["llm"] = ask
        detectors["hybrid_llm"] = lambda x: hybrid.combine(
            {"rules": detectors["rules"](x), "ml": detectors["logreg"](x), "llm": ask(x)})
    challenge = pd.read_json(ROOT / "config" / "challenge.json")
    wrap = lambda df: [preprocess(r.text[:20000], Source(getattr(r, "source", "user"))) for r in df.itertuples()]
    v, t, c = wrap(val), wrap(test), wrap(challenge)
    report = {"sizes": {"train": len(train), "validation": len(val), "test": len(test)}, "models": {}}
    for name, fn in detectors.items():
        threshold = best_threshold(val.label, [fn(x) for x in v])
        scores, latency = timed(fn, t)
        pred = [int(s >= threshold) for s in scores]
        cpred = [int(fn(x) >= threshold) for x in c]
        result = metrics(test.label, pred)
        result.update(threshold=threshold, latency_ms=latency, f1_ci95=f1_interval(test.label, pred))
        result["challenge_accuracy"] = {k: float((g.pred == g.label).mean())
            for k, g in challenge.assign(pred=cpred).groupby("category")}
        report["models"][name] = result
        errors = test.assign(score=scores, pred=pred)
        errors[errors.pred != errors.label][["text", "label", "score"]].to_csv(ROOT / "reports" / f"errors_{name}.csv", index=False)
        ConfusionMatrixDisplay(np.array(result["matrix"]), display_labels=["safe", "injection"]).plot()
        plt.title(name); plt.savefig(ROOT / "reports" / f"confusion_{name}.png"); plt.close()
        if name == "hybrid":
            hybrid.CONFIG.write_text(json.dumps({"threshold": threshold}))
    (ROOT / "reports" / "report.json").write_text(json.dumps(report, indent=2))
    table = pd.DataFrame(report["models"]).T[["accuracy", "precision", "recall", "f1", "fpr", "fnr", "latency_ms"]]
    (ROOT / "reports" / "report.md").write_text(table.to_markdown())
    print(table)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--llm", action="store_true")
    run(parser.parse_args().llm)
