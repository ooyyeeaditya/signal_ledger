# Engineering notes

## Data contract

CSV must use the precise columns in `data/import_example.csv`. Each record describes an event with an amount in USD, age in days, attempts including the current attempt and failed attempts within the previous 24 hours, a boolean mismatch flag, and pseudonymous transaction/account/device/destination tokens. Source sets (demo vs imported) remain isolated. A transaction ID is globally unique; each CSV import is committed atomically. SQL parameters are bound; no raw SQL comes from a user.

Entity relationship graph: transaction -> account, device, and destination. The SQL CTEs perform distinct-account degree aggregation for the current source dataset. Links are transactions sharing either device or destination. Logistic regression then consumes both count features plus payment-event features. This is graph-derived feature engineering, not a trained graph neural network or full GraphRAG.

## ML decisions

The generator creates 10,000 transactions with seeded random factors and noisy Bernoulli synthetic labels. 7,500 records train the pipeline, 2,500 are held out with a stratified seed-42 split. The sklearn pipeline applies log1p to skewed amount/age, standardization, then logistic regression. We compare against a handcrafted risk score using failures and address mismatch, and a PyTorch MLP (32/16 hidden units, ReLU, AdamW and BCEWithLogitsLoss). Ablation removes both graph degree features and refits an otherwise identical pipeline on the same split; this tests the incremental effect within the simulated setup. Model drivers are positive signed contributions in standardized log-odds space. They are associations, not causal findings.

The illustrative high-priority threshold is 0.35, and medium is 0.15. This is not an empirically optimized real-world decision threshold. Evaluation displays precision/recall and false positives/negatives at 0.15, 0.35 and 0.65 so a reviewer can reason about workload and missed cases. High-priority payment value is the sum of payments, not expected loss. Inputs above the generator's rough upper support are flagged in the overview as out-of-range.

## AI architecture

Default retrieval: TF-IDF bigrams, cosine similarity, top-three passages and low-relevance abstention. Hybrid mode: attention-mask mean-pooled Hugging Face transformer embeddings; L2-normalized vectors; 45% lexical + 55% semantic score. We use a tiny original educational knowledge base to make the system self-contained.

Default assistant orchestrates deterministic read-only steps (case, relationships, retrieval, grounded extract). The external agent executes allowlisted read-only function tools with no case-selection argument, bounded rounds, no financial side effects, server-side citation whitelist and a local fallback. An external model does not get raw IDs or SQLite access. It may see whatever the user includes in their question, so explicit consent and privacy warnings are important. External LLM calls have variable cost and latency; provider-reported total tokens and observed latency are recorded in the response where available. Citation checks alone do not defeat prompt injection or hallucination.

Retrieval test set contains eight hand-authored questions and expected passage IDs. Hit@3 = fraction with the expected reference among up to three results. MRR@3 = mean reciprocal rank. This is a small in-domain smoke benchmark, not a general QA or factuality benchmark.

## Before a real deployment

Use time-ordered, leakage-safe training/validation/test partitions, processor-confirmed fraud/dispute outcomes, metrics across merchant strata, cost-sensitive thresholds, feature drift alerts, versioned models, PII tokenization upstream, authentication, per-merchant tenancy, permissions, encryption, retention and review of provider data-processing policies. Add a larger retrieval/response evaluation dataset, adversarial testing, source versioning and test citations at the claim level.
