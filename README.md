# SignalLedger
**Explainable payment-risk review and dispute-evidence assistant for online merchants**

SignalLedger is an independent portfolio project for small merchants who need to review payment attempts, identify related transaction activity, prepare dispute evidence, and record human review decisions. It is not affiliated with PayPal or any payment processor. It never processes, blocks, refunds or charges payments.

## What you can do

- Open the demo workspace immediately, or import a pseudonymized CSV of merchant payment events.
- Rank transactions by an interpretable scikit-learn risk model; inspect positive feature contributions.
- Explore relationships between accounts through shared device and destination tokens. The risk model uses distinct-account counts from these entity relationships.
- Ask a review assistant questions; receive retrieved playbook references, an inspectable workflow trace and suggested review checks.
- Optionally use a compatible LLM API with bounded read-only function calling. The app can also work entirely locally.
- Record a review disposition and rationale; inspect the persisted SQLite audit trail.
- Review held-out synthetic ML performance, precision/recall trade-offs, baseline comparison and a trained PyTorch challenger.

## Quick start — Windows (PowerShell)

Install Python 3.11 or 3.12. Extract the ZIP, open a terminal **inside the SignalLedger folder** and execute:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser. API documentation: http://127.0.0.1:8000/docs.

If you have Python 3.11 instead, replace `-3.12` with `-3.11`. The explicit executable avoids PowerShell activation-policy issues. There is no API key, Node.js build, GPU or model download required for the standard local mode.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

### Docker

```bash
docker compose up --build
```

Open http://127.0.0.1:8000. A named volume retains the SQLite file. The Docker image contains the base local service, not large optional transformer dependencies. The image does not require a GPU or API key. To stop: `docker compose down`. To erase imported data and audit history permanently: `docker compose down -v` (destructive; use only intentionally).

## 90-second recruiter demo

1. Open the demo queue. Explain that the score was trained on synthetic data, and is a triage score rather than a fraud probability for real payments.
2. Select SL-1042. Inspect the positive model contributions and the account/device/destination facts.
3. Open **Links**. The same device appears across five accounts and the same destination across four; show the related transactions.
4. Open **Assistant**, choose the dispute evidence prompt and inspect cited PB-05 and the workflow trace.
5. Open **Review**, save a rationale and a disposition, and verify the audit history.
6. Open **Model evaluation**. Compare rule baseline, logistic regression and the trained PyTorch MLP on the same 2,500 synthetic test rows. Discuss threshold trade-offs.
7. Download the CSV template, import it and show that the model and relationship counts update from uploaded records.

## Architecture

```mermaid
flowchart LR
  U[Merchant reviewer] --> UI[HTML / CSS / JavaScript]
  UI --> API[FastAPI]
  API --> DB[(SQLite transactions and audit)]
  DB --> G[Entity relationship aggregation]
  G --> ML[scikit-learn pipeline]
  ML --> API
  API --> AG[Bounded review workflow]
  AG --> R[TF-IDF / optional transformer retrieval]
  R --> KB[Review playbook]
  AG --> L[Optional LLM tool-calling agent]
  L --> AG
  AG --> UI
  D[Synthetic data generator] --> B[Held-out model benchmark]
  D --> N[PyTorch MLP challenger]
```

## Optional advanced AI stack

The default mode uses actual TF-IDF retrieval and extracts relevant passages locally. It does **not** pretend to be an LLM. Both optional AI features below have real implementations.

### 1. PyTorch neural-network challenger
Windows (use your virtual environment Python; on Linux/macOS activate it first):

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m backend.ml.neural
```

The two-hidden-layer MLP uses AdamW, binary cross-entropy with logits, minibatch optimization, fixed seeds and normalized feature inputs. It trains on the same split as the logistic baseline. The report is saved to `data/neural_metrics.json`, and the small model checkpoint to `data/neural_metrics.pt`. Refresh the Model evaluation screen.

The included report/checkpoint were trained with PyTorch 2.7.1 CPU. The deployed scorer remains the simpler logistic regression model; the neural model is an evaluated challenger, not silently substituted.

### 2. Hugging Face Transformers + hybrid RAG

```powershell
.\.venv\Scripts\python.exe -m pip install "transformers>=4.44,<5"
.\.venv\Scripts\python.exe -c "from transformers import AutoTokenizer,AutoModel; m='sentence-transformers/all-MiniLM-L6-v2'; AutoTokenizer.from_pretrained(m); AutoModel.from_pretrained(m)"
$env:RAG_MODE="hybrid"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

The second command explicitly downloads the public pretrained embedding model into the local Hugging Face cache (requires Internet). The runtime loads only local files, performs attention-mask-aware mean pooling and L2 normalization, then combines semantic cosine similarity with lexical similarity. If weights are absent, the app reports TF-IDF fallback rather than claiming transformer retrieval. You may provide a local model directory with `EMBEDDING_MODEL`.

Run `python -m scripts.evaluate_rag` with RAG_MODE set to lexical or hybrid to compare retrieval metrics and latency. Each run replaces `docs/rag_benchmark.json` with a new report. Separate included `rag_benchmark_lexical.json` and `rag_benchmark_hybrid.json` reports are the recorded development runs; the evaluation dashboard displays both.

### 3. Optional external LLM API / tool calling

Copy `.env.example` to `.env`, fill in your own provider key and compatible model name, and set `ENABLE_EXTERNAL_LLM=1`. Start with:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --env-file .env --host 127.0.0.1 --port 8000
```

In the Assistant tab, explicitly select the consent checkbox. The configured chat-completions provider must support function tool calling. The bounded agent chooses among three allowlisted read-only tools: inspect case, inspect graph counts, and retrieve relevant guidance. It has up to three API turns and validates cited reference IDs against retrieved passages; it falls back to local guidance on failure.

Only the question, non-identifying feature summaries and playbook passages may be sent to the provider. Transaction/account/device/destination IDs and review notes are not sent. Do not include identifying or card data in the question. API calls may incur provider charges. No key is bundled; the user supplies their own key, and keys stay server-side. Citation validation does not establish factual accuracy—human review remains essential.

## Testing and reproducibility

From the project root:

```bash
python -m unittest discover -v
python -m scripts.evaluate_rag
```

Optional browser test (requires browser binaries):

```bash
python -m pip install playwright
python -m playwright install chromium
python -m tests.browser_smoke
```

`CHROMIUM_PATH` can point to an alternative local Chromium binary; `CAPTURE_SCREENSHOTS` collects screenshots of demo flows. The browser test uses an isolated temporary database. Tests exercise import validation and atomicity, graph counts, scoring, persistence, grounded retrieval, abstention, API routes and mocked tool calls.

## Recorded evaluation results

| Experiment | ROC-AUC | Average precision |
|---|---:|---:|
| Rule baseline | 0.6554 | 0.2232 |
| Logistic, no graph features | 0.7172 | 0.2952 |
| Logistic, with graph features | 0.7880 | 0.4025 |
| PyTorch MLP | 0.7820 | 0.3811 |

On the eight-query playbook benchmark, lexical hit@3 was 1.000 and MRR@3 was 0.9375; hybrid transformer hit@3 and MRR@3 were 1.000. These are small synthetic/in-domain experiments, not real-world performance claims. The deployed score is intentionally human-reviewed, and at the illustrative high threshold the test recall is only 23.3%. See the threshold trade-off table.

The development run passed all nine API integration tests and the desktop/mobile Chromium smoke test. The PyTorch challenger and pretrained transformer were both run. External provider calls were tested using mocked HTTP responses; no live key was used. Docker files are supplied but the container build was not executed in this environment.

## Project layout

```text
SignalLedger/
├── backend/
│   ├── app/                 FastAPI, SQLite, RAG, LLM tools
│   ├── knowledge/           Original educational playbook
│   └── ml/                  Synthetic dataset, features, models, metrics
├── frontend/                Responsive dashboard (no external runtime)
├── data/                    Example CSV, trained neural report/checkpoint
├── tests/                   API integration and browser smoke test
├── scripts/                 Reproducible retrieval benchmark
├── docs/                    Architecture, evaluation, interview prep
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── requirements-ai.txt
├── .env.example
└── README.md
```

## Data, privacy and limitations

- Data is synthetic by design; neither training nor demo data comes from PayPal. Actual merchant CSV is for exploratory review only. The simulated label-generating assumptions shape all model results.
- This is a local single-user prototype. Do **not** expose it publicly without authentication, authorization, HTTPS, encrypted storage, rate limiting, retention/deletion policies, audit access controls and deployment security review.
- Use only pseudonymous IDs and necessary fields. Validation rejects many malformed inputs but cannot guarantee that tokens contain no personal data. No payment processor credentials or card details should enter the system.
- The demo includes an illustrative review queue and does not simulate confirmed real case outcomes. The graph uses direct token equality and counts; shared identifiers are not proof of fraud.
- Features are computed from the current source workspace; real-time production features must be point-in-time to avoid look-ahead leakage. A real fraud system needs confirmed historical outcomes, temporal validation, merchant-specific calibration, fairness analysis, drift monitoring and operational cost evaluation.
- The internal playbook is original educational guidance, **not PayPal's policy**, legal advice or a promise of successful dispute resolution. Check official processor portals for specific requirements and deadlines.
- A public-facing commercial version would need validated data and dedicated security/compliance work before any consequential use.
