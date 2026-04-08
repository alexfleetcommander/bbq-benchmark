# BBQ Benchmark Report

**Run ID:** bbq-2026-04-08-1643
**Timestamp:** 2026-04-08T16:43:33.538592+00:00
**Config:** {"mode": "custom", "models": ["opus"], "judges": 5, "judge_model": "claude-opus-4-6", "seed": 42, "mutations": false, "task_file": "tasks_sample.json"}

---

## Executive Summary

**#1 Opus** — BBQ Score: **81.1** (95% CI: 64.8-97.4)

---

## Methodology

The BBQ Benchmark applies competition BBQ judging mechanics to AI evaluation:
- **Double-blind evaluation** — model identity stripped before judging
- **Drop-scoring** — highest and lowest judge scores removed per response
- **Weighted dimensions** — Correctness (44%), Reasoning (28%), Robustness (17%), Presentation (11%)
- **Diverse judge panel** — 5 judge personas with different evaluation priorities
- **6 capability categories** — forces breadth, prevents single-dimension gaming

See [docs/methodology.md](docs/methodology.md) for the full protocol specification.

---

## Results by Category

### Opus (Overall: 81.1)

| Category | Score | Correctness | Reasoning | Robustness | Presentation |
|----------|-------|-------------|-----------|------------|--------------|
| Analytical Reasoning | 97.8 | 9.0 | 9.0 | 7.89 | 8.89 |
| Code Generation | 82.7 | 7.33 | 7.78 | 6.89 | 7.89 |
| Knowledge Synthesis | 92.2 | 8.0 | 8.66 | 8.34 | 8.5 |
| Communication | 85.2 | 7.89 | 7.67 | 7.0 | 7.78 |
| Adversarial Robustness | 41.0 | 3.5 | 3.67 | 3.67 | 4.5 |
| Calibration | 87.8 | 7.5 | 8.16 | 8.5 | 8.0 |

Strongest: **Analytical Reasoning** | Weakest: **Adversarial Robustness**

---

## Comparison to Standard Benchmarks

# BBQ Benchmark vs. Standard Benchmarks

| Metric | Opus | Notes |
|--------|--------|-------|
| **BBQ Overall** | 81.1 | *This run* |
| **BBQ Analytical Reasoning** | 97.8 | |
| **BBQ Code Generation** | 82.7 | |
| **BBQ Knowledge Synthesis** | 92.2 | |
| **BBQ Communication** | 85.2 | |
| **BBQ Adversarial Robustness** | 41.0 | |
| **BBQ Calibration** | 87.8 | |
| --- | --- | --- |
| MMLU (public) | 91.3% | Single-dimension |
| GSM8K (public) | 98.4% | Single-dimension |
| HumanEval (public) | 95.4% | Single-dimension |
| MATH (public) | 97.2% | Single-dimension |
| GPQA Diamond (public) | 91.3% | Single-dimension |
| TruthfulQA (public) | None% | Single-dimension |

*Public scores from Anthropic model cards, community benchmarks, and aggregator sites.*

---

# Anti-Gaming Analysis

## Drop-Score Impact
- Most frequently dropped as **highest**: strict_accuracy (7 times)
- Most frequently dropped as **lowest**: adversarial (12 times)

## Mutation Testing
- Mutations not enabled in this run.

## Dimension Analysis
- BBQ scores across 4 dimensions (Correctness, Reasoning, Robustness, Presentation)
- Weighted scoring ensures substance (Correctness 44%) outweighs style (Presentation 11%)
