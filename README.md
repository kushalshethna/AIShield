# AIShield
Prompt injection detection: rules, TF-IDF models (Logistic Regression, Random Forest), optional LLM, and a hybrid score.

## Run (Python 3.10-3.12)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    pytest -v
    python -m aishield.evaluate      # downloads data, trains, writes reports/
    streamlit run app.py

## Optional LLM detector (any OpenAI-compatible API)
Set environment variables LLM_BASE_URL, LLM_MODEL and LLM_API_KEY, then tick the box in the app,
or run `python -m aishield.evaluate --llm`. The .env file is not loaded automatically.

## Data
[deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections), Apache 2.0, binary labels.
The published test split is kept; duplicates are removed and 20% of train is used for validation and thresholds.
config/challenge.json is a tiny hand-written smoke set (12 cases), not a benchmark.

## Method and limitations
- Results appear in reports/ after you run evaluation. None are claimed here.
- Compare hybrid with each single detector, using the F1 confidence intervals, before claiming improvement.
- Hybrid weights are fixed by hand; the dashboard uses the threshold tuned without the LLM.
- Small, narrow dataset. Paraphrases, other languages, leetspeak, nested encodings and images may bypass detection.
- Rules can flag text that only discusses attacks.
- The LLM judge can itself be injected. Never let a detector be your only control: use least privilege,
  keep untrusted content out of system prompts, validate outputs, and require approval for risky actions.
- Do not expose this app publicly without authentication and rate limits.
