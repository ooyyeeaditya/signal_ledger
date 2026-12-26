# Resume and interview preparation

## Resume entry (adapt to what you personally understand and can demonstrate)

**SignalLedger — Explainable Payment Risk & Dispute Triage | Python, FastAPI, scikit-learn, PyTorch, SQL, RAG, Transformers, Docker**

- Built a local merchant review workbench that scores pseudonymized payment events, derives entity-link features in SQLite, explains risk signals and persists review decisions in an audit trail.
- Benchmarked logistic regression, a rules baseline and a PyTorch MLP on 10,000 seeded synthetic transactions; exposed held-out ROC-AUC, average precision and threshold-dependent precision/recall.
- Implemented citation-grounded TF-IDF retrieval, optional transformer hybrid retrieval and bounded read-only LLM function calling, with fallback, token/latency reporting and automated integration tests.

Do not claim production use, real fraud detection accuracy, commercial customers, PayPal data, full GraphRAG, multi-agent research, live provider tests or GPU training. The existing framework is a portfolio prototype.

## Why this is relevant to the role

| Job skill | What to demonstrate |
|---|---|
| LLM / RAG | Retrieve playbook references, explain cosine similarity and cite retrieved text |
| Agentic systems / tool use | Walk through the optional tool-call loop, allowlist, validation and fallback |
| ML/statistics | Discuss why AP is useful for imbalanced outcomes, confusion matrix and threshold decisions |
| Deep learning/PyTorch | Explain MLP, BCEWithLogitsLoss, minibatch training, overfitting |
| Transformers/NLP | Describe attention, tokenization, mask-aware pooling and fine-tuning vs embedding |
| Python/SQL | Explain FastAPI endpoints, Pydantic validation, CTEs, bound SQL parameters and atomic imports |
| Graph technologies | Explain device/destination account degree and direct co-association; why no GNN yet |
| Evaluation/research | Discuss baseline comparison, held-out test limitations, MRR@3 and future adversarial evals |
| Responsible AI | Human review, explicit external LLM consent, data minimalism, no automated financial actions |

## Likely questions

**Why logistic regression over a neural network for deployment?** Interpretability, low CPU cost and simplicity. The neural MLP is an evaluated challenger rather than assumed superior. Explain the actual held-out results.

**Why is the synthetic ROC-AUC not production evidence?** Labels are generated from assumed feature relationships; the synthetic distribution is not real payment behavior. Real deployment requires confirmed labels, time-based splits and monitoring.

**What is GraphRAG and is this GraphRAG?** GraphRAG can use explicit entity/relationship retrieval to augment model context. This prototype combines graph-derived transaction context with passage RAG; it does not claim to be a full GraphRAG implementation.

**What is the agent allowed to do?** Read selected redacted features, count relationships and read retrieved references. It cannot choose another case, charge/refund money or modify reviews. Human decisions are separate.

**What would you improve next?** Temporal feature computation and leakage-safe labels, calibration, realistic eval datasets, claim-level citation checks, merchant tenancy and security, review feedback with controlled retraining.
