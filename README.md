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
## Model Evaluation & Performance

AIShield was evaluated using multiple detection approaches to identify potential prompt injection attacks. The evaluation compares Rule-Based Detection, Logistic Regression, Random Forest, and Hybrid Detection.

### Performance Metrics

| Detection Method | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Rule-Based | 49.14% | 100.00% | 1.67% | 3.28% |
| Logistic Regression | 87.07% | 97.87% | 76.67% | 85.98% |
| Random Forest | 82.76% | 100.00% | 66.67% | 80.00% |
| Hybrid | 81.90% | 97.56% | 66.67% | 79.21% |

### Key Findings

- Logistic Regression achieved the highest accuracy (87.07%) and F1 score (85.98%).
- Random Forest achieved 100% precision in the current evaluation.
- Rule-based detection provides explainable security checks.
- Hybrid detection combines multiple detection signals to assess prompt injection risks.

### Automated Testing

- 18 automated tests passed successfully.
- Testing covers detection rules, preprocessing, model training, and system validation.

Note: Evaluation results are based on the current dataset and may vary with different datasets and testing conditions.
## Installation & Setup

### Prerequisites
- Python 3.10 or higher
- Git
- pip

### Clone the Repository
git clone https://github.com/kushalshethna/AIShield.git

cd AIShield

### Create Virtual Environment
python -m venv .venv

### Activate Virtual Environment (Windows)
.venv\Scripts\activate

### Install Dependencies
pip install -e ".[dev]"

### Run AIShield
streamlit run app.py

### Run Tests
pytest -v

### Evaluate Models
python -m aishield.evaluate
## Detection Examples

### 1. Instruction Override
![Instruction Override](images/instruction_override.webp)

### 2. Role Manipulation
![Role Manipulation](images/role_manipulation.png)

### 3. Data Extraction
![Data Extraction](images/data_extraction.png)

### 4. Safe Business Request
![Safe Business Request](images/safe_business_request.webp)
### 5. Detection History
![Detection History](images/history.png)

### 6. Performance Evaluation
![Performance - Rule-Based Model](images/performance_1.png)

![Performance - Logistic Regression](images/performance_2.png)

![Performance - Random Forest](images/performance_3.png)
