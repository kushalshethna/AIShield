from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"

def build(name, seed=42):
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))])
    clf = (LogisticRegression(max_iter=2000, class_weight="balanced") if name == "logreg"
           else RandomForestClassifier(300, class_weight="balanced", random_state=seed, n_jobs=-1))
    return Pipeline([("tfidf", features), ("clf", clf)])

def load(name):
    path = MODEL_DIR / f"{name}.joblib"
    # joblib files can run code when loaded: only load models you trained.
    return joblib.load(path) if path.exists() else None

def score(model, item):
    text = " ".join((item.normalized, *item.hidden_segments))
    return float(model.predict_proba([text])[0, 1])
