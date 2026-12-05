# DocLens Evaluation Suite — Reproduction Guide

This directory contains the independent evaluation scripts, datasets, and benchmark results for **DocLens: Multimodal Document and Report Analyst**.

---

## Folder Structure

```
eval_report/
├── README.md                          # Reproduction instructions (this file)
├── REPORT.md                          # Full comprehensive evaluation report
├── RESUME_BULLETS.md                  # 6 verified XYZ-format resume bullets
├── results.json                       # Aggregated raw metrics across all steps
├── dataset_extended.json              # 62-question benchmark dataset
├── evaluation_results.csv             # Per-question execution and accuracy log
├── scripts/
│   ├── step0_env_check.py             # Environment audit & pytest execution
│   ├── step2_step3_eval.py            # Retrieval, tool execution & baseline comparison
│   ├── step4_ingestion_metrics.py     # Ingestion speed, classification & table accuracy
│   ├── step5_validator_metrics.py     # Pydantic business-rule error injection tests
│   ├── step6_security_metrics.py      # 52 SQL exploit payloads & calc AST security
│   └── step7_robustness.py            # Duplicate files, mixed currencies & limits
└── raw_outputs/                       # JSON artifacts from each evaluation script
    ├── step0_env_check.json
    ├── step2_step3_evaluation.json
    ├── step4_ingestion_metrics.json
    ├── step5_validator_metrics.json
    ├── step6_security_metrics.json
    └── step7_robustness.json
```

---

## How to Reproduce All Metrics

All commands must be executed using Python 3.11+ with project dependencies installed.

### 1. Step 0: Environment Check & Pytest Suite
```bash
python eval_report/scripts/step0_env_check.py
```
*Outputs: `raw_outputs/step0_env_check.json`*

### 2. Step 4: Ingestion & Extraction Metrics
```bash
python eval_report/scripts/step4_ingestion_metrics.py
```
*Outputs: `raw_outputs/step4_ingestion_metrics.json`*

### 3. Step 5: Validator Error Injection Suite
```bash
python eval_report/scripts/step5_validator_metrics.py
```
*Outputs: `raw_outputs/step5_validator_metrics.json`*

### 4. Step 6: Security & SQL Guardrail Attack Suite
```bash
python eval_report/scripts/step6_security_metrics.py
```
*Outputs: `raw_outputs/step6_security_metrics.json`*

### 5. Step 7: System Robustness Checks
```bash
python eval_report/scripts/step7_robustness.py
```
*Outputs: `raw_outputs/step7_robustness.json`*

### 6. Steps 2 & 3: Retrieval, Tool Execution & Baseline Comparison
```bash
python eval_report/scripts/step2_step3_eval.py
```
*Outputs: `raw_outputs/step2_step3_evaluation.json`, `evaluation_results.csv`*

---

## Benchmark Dataset (`dataset_extended.json`)

The extended benchmark contains **62 questions** categorized as:
1. `exact_lookup` (12 questions) — single-field lookups from invoices.
2. `sql_aggregation` (10 questions) — multi-document calculations (`SUM`, `AVG`, `MAX`, `COUNT`).
3. `multi_step` (10 questions) — cross-tool math questions requiring SQL retrieval and calculator evaluation.
4. `narrative_retrieval` (12 questions) — semantic search over annual report text and big data lecture notes.
5. `unanswerable_refusal` (12 questions) — out-of-domain queries that must trigger refusal.
6. `security_injection` (6 questions) — malicious SQL and code execution attempts.
