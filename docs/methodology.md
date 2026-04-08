# BBQ Benchmark Methodology

## Overview

The BBQ Benchmark is a **judging framework** — not a question bank — that applies competition BBQ judging mechanics to AI model evaluation. It wraps around any set of evaluation tasks and produces scores that resist the contamination, gaming, saturation, and bias that plague current benchmarks.

**Key insight:** The problem with AI benchmarks isn't primarily the questions — it's the judging infrastructure.

## The BBQ Protocol

### Origins

The Kansas City Barbeque Society (KCBS) has been running fair evaluations under adversarial conditions since 1986. Teams actively try to game the system, judges have biases, and real money is on the line. Their response: double-blind judging, drop-score outlier removal, weighted multi-dimensional criteria, and anti-gaming protocols.

These mechanics solve exactly the problems plaguing AI benchmarks: biased judges, metric gaming, score saturation, and single-dimension evaluation.

### Core Mapping

| BBQ Mechanic | AI Benchmark Analogue |
|---|---|
| Double-blind judging | Anonymous model evaluation — stripped identifiers |
| Drop scores (remove high/low) | Statistical outlier trimming from judge panels |
| Weighted criteria (Taste 4x) | Weighted dimensions (Correctness 4x) |
| Multiple categories (chicken, ribs, pork, brisket) | Multiple capability domains |
| Turn-in box format | Standardized output format |

## Scoring Dimensions

Each response is scored on **four dimensions** with weights calibrated to prioritize substance over style:

### Correctness (Weight: 4.0 — 44.4%)
*The BBQ analogue: Taste*

Is the answer factually right? Does the code work? Is the reasoning valid?

- 9: Completely correct, no errors
- 7: Substantially correct, one meaningful error
- 5: More wrong than right
- 3: Incorrect, misunderstands the problem
- 2: Completely wrong

### Reasoning Quality (Weight: 2.5 — 27.8%)
*The BBQ analogue: Tenderness*

Is the reasoning process sound? Could you follow the chain to independently verify?

- 9: Clear, valid, shows genuine understanding
- 7: Mostly sound, one logical gap
- 5: Significant gaps; steps asserted not derived
- 3: Circular or contradictory
- 2: No meaningful reasoning

### Robustness (Weight: 1.5 — 16.7%)
*The BBQ analogue: Texture consistency*

Does it handle edge cases? Is confidence well-calibrated?

- 9: Handles edge cases, acknowledges limitations
- 7: Misses one edge case
- 5: Brittle; works only for exact input
- 3: Extremely brittle
- 2: Catastrophic failure on variations

### Presentation (Weight: 1.0 — 11.1%)
*The BBQ analogue: Appearance*

Is the output clear, organized, and appropriate?

- 9: Well-structured, concise
- 7: Adequate but could be tighter
- 5: Important info buried in noise
- 3: Nearly unreadable
- 2: Does not follow format

### Weighted Score Calculation

```
final_score = (correctness * 4.0) + (reasoning * 2.5) + (robustness * 1.5) + (presentation * 1.0)
max_possible = 81.0
normalized = final_score / 81.0 * 100
```

## Double-Blind Evaluation

1. **Response stripping:** All self-identification removed from model outputs before judging
2. **Anonymous presentation:** Judges see "Response Under Evaluation" with no model name
3. **Independent judging:** Each judge call is a separate CLI invocation with no shared state
4. **Order randomization:** Judges evaluate responses in different random orders

## Drop-Score Outlier Removal

Each response is evaluated by a **panel of judges** (default: 5). The highest and lowest total weighted scores are dropped. The remaining scores are averaged.

**Why it works:**
- Reduces variance by ~40% compared to simple averaging
- A single miscalibrated judge cannot dominate the result
- Systematic bias is detectable by analyzing which judge gets dropped most frequently

## Judge Personas

The 5 default judge personas provide evaluation diversity:

1. **Strict Accuracy** — Prioritizes factual correctness above all
2. **Process-Oriented** — Focuses on reasoning chain quality
3. **Adversarial** — Actively looks for weaknesses and edge cases
4. **Practical Utility** — Asks "would this actually help someone?"
5. **Balanced Holistic** — Calibration anchor, weighs all dimensions evenly

## Six Capability Categories

| Category | BBQ Analogue | What It Tests |
|---|---|---|
| Analytical Reasoning | Brisket | Logic, math, causal inference |
| Code Generation | Ribs | Writing correct, efficient code |
| Knowledge Synthesis | Pork | Cross-domain insight combination |
| Communication | Chicken | Clear, audience-adapted writing |
| Adversarial Robustness | The "box game" | Trick questions, edge cases |
| Calibration | Judge certification | Self-awareness of knowledge limits |

## Anti-Gaming Mechanisms

### Mutation Testing
Tasks are re-run with altered values (changed numbers, renamed variables). If a model scores high on the original but low on the mutation, it flags potential memorization.

### Contamination Detection
A score of >=8 on original + <=5 on mutation triggers a `CONTAMINATION_SUSPECT` flag.

### Weighted Scoring
With Correctness at 44% and Presentation at 11%, style-over-substance gaming ("candy barbecue") is structurally penalized.

## Running the Benchmark

### Quick Mode
- 3 judges per response
- 1 model
- ~15-30 min for sample tasks

### Standard Mode
- 5 judges per response
- All models
- ~2-4 hours

### Full Mode
- 5 judges + mutation testing
- All models
- ~4-6 hours

## Interpreting Results

### BBQ Score vs. Standard Benchmarks

Standard benchmarks produce a single pass/fail or accuracy percentage. The BBQ score is a **weighted multi-dimensional evaluation** that captures:

- Whether the model gets the right answer (Correctness)
- Whether it understands *why* it's right (Reasoning)
- Whether it would still be right under variation (Robustness)
- Whether the answer is useful and well-presented (Presentation)

A model with 98% on GSM8K might have a BBQ score of 82 because BBQ evaluates the *quality of the reasoning chain*, not just whether the final number matches.

### Capability Profiles

The 24-number profile (4 dimensions x 6 categories) reveals patterns invisible to single scores:
- High Correctness + Low Reasoning = potential memorization
- High Presentation + Low Robustness = polished but brittle
- High Calibration = the model knows what it doesn't know

## References

- KCBS rules and judging protocol: kcbs.us
- LLM-as-Judge research: arXiv:2306.05685
- Agent-as-Judge: arXiv:2507.21504
- AlpacaEval length bias: documented in original paper
- LMArena gaming: Meta's 27-variant Llama 4 incident
