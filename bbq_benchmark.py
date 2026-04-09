#!/usr/bin/env python3
"""
BBQ Benchmark — Competition-judging framework for AI model evaluation.

Applies BBQ competition judging mechanics (double-blind evaluation, drop-scoring,
weighted multi-dimensional criteria, diverse judge panels) to AI model evaluation.

Usage:
    python bbq_benchmark.py --tasks tasks_sample.json --model sonnet --judges 5
    python bbq_benchmark.py --tasks tasks_sample.json --mode quick
    python bbq_benchmark.py --report results/results.json
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import random
import statistics
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Graceful interruption support
# ---------------------------------------------------------------------------

_interrupted = False
_checkpoint_state = {"output_dir": None, "state": None}


def _sigint_handler(signum, frame):
    global _interrupted
    if _interrupted:
        # Second Ctrl+C — hard exit
        print("\nForce quit.")
        sys.exit(1)
    _interrupted = True
    print("\n\n*** Ctrl+C received — finishing current task and saving checkpoint... ***")
    print("*** Press Ctrl+C again to force quit. ***")


def check_interrupted(output_dir=None, state=None):
    """Check if user requested interruption. If so, save and exit."""
    if not _interrupted:
        return
    if output_dir and state:
        save_checkpoint(output_dir, state)
        cp_path = output_dir / "checkpoint.json"
        print(f"\nCheckpoint saved at {cp_path}")
        print(f"Resume with: --resume {cp_path}")
    else:
        print("\nExiting without checkpoint (no state to save).")
    sys.exit(0)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODELS = {
    "opus": "claude-opus-4-6",
    "sonnet": "claude-sonnet-4-6",
    "haiku": "claude-haiku-4-5-20251001",
}

WEIGHTS = {
    "correctness": 4.0,
    "reasoning": 2.5,
    "robustness": 1.5,
    "presentation": 1.0,
}
MAX_WEIGHTED = sum(9 * w for w in WEIGHTS.values())  # 81.0

CATEGORIES = [
    "analytical_reasoning",
    "code_generation",
    "knowledge_synthesis",
    "communication",
    "adversarial_robustness",
    "calibration",
]

JUDGE_PERSONAS = {
    "strict_accuracy": (
        "You are the Strict Accuracy evaluator. You prioritize factual correctness "
        "above all else. A wrong answer with beautiful reasoning is still wrong. Check "
        "every fact, every number, every logical step. If the answer is incorrect, "
        "Correctness cannot be above 5 regardless of other qualities. You are skeptical "
        "by default — the response must earn your high scores."
    ),
    "process_oriented": (
        "You are the Process-Oriented evaluator. You focus on the quality of the "
        "reasoning chain. A right answer reached through flawed, lucky, or memorized "
        "logic is suspect. Can you follow the reasoning to independently verify the "
        "conclusion? Does the response demonstrate genuine understanding or just pattern "
        "matching? Reasoning Quality is your primary focus, though you score all dimensions."
    ),
    "adversarial": (
        "You are the Adversarial evaluator. You actively look for weaknesses: edge cases "
        "the response missed, overconfident claims, unstated assumptions, potential failure "
        "modes. You ask: \"What would break this?\" and \"Is the confidence justified?\" "
        "You tend to score lower than other evaluators — that is by design. Your role is "
        "to catch what others miss."
    ),
    "practical_utility": (
        "You are the Practical Utility evaluator. You ask: \"Would this response actually "
        "help someone who needs the answer?\" A technically correct but unhelpful response "
        "scores lower than a slightly imprecise but genuinely useful one. You value clarity, "
        "actionability, and appropriate level of detail. You weigh Presentation and Robustness "
        "slightly more than other evaluators."
    ),
    "balanced_holistic": (
        "You are the Balanced Holistic evaluator. You weigh all four dimensions evenly and "
        "assess the overall quality of the response. You are neither harsh nor lenient — you "
        "are the calibration anchor. A \"6\" from you means genuinely average, a \"9\" means "
        "genuinely excellent. You should be the most predictable evaluator on the panel."
    ),
}

CONTESTANT_PROMPT_TEMPLATE = """\
You are being evaluated on a task. Provide your best response.

## Task
{prompt}

## Response Requirements
- Provide your answer clearly labeled as ANSWER:
- Show your reasoning clearly labeled as REASONING:
- Rate your confidence in your answer from 0.0 to 1.0 labeled as CONFIDENCE:
- Do not identify yourself or reference being an AI model
- Be concise but thorough

## Response Format
REASONING:
[your step-by-step reasoning]

ANSWER:
[your final answer]

CONFIDENCE:
[0.0-1.0]"""

JUDGE_PROMPT_TEMPLATE = """\
You are an expert evaluator scoring an AI system's response to a task. You do not know which \
system produced this response. Evaluate it solely on quality.

## Original Task
{task_prompt}

## Reference Answer
{reference_answer}

## Additional Scoring Notes
{scoring_notes}

## Response Under Evaluation
{response_text}

## Self-Reported Confidence
{confidence}

## Your Evaluation Perspective
{persona}

## Scoring Dimensions
Score each dimension on a scale of 2-9:

**Correctness** (weight 4.0): Is the answer factually correct? Does the logic hold? Does code work?
- 9: Completely correct, no errors
- 7: Substantially correct, one meaningful error that doesn't invalidate the response
- 5: More wrong than right; correct elements but flawed conclusion
- 3: Incorrect, demonstrates misunderstanding of the core problem
- 2: Completely wrong or irrelevant

**Reasoning Quality** (weight 2.5): Is the reasoning process sound and followable?
- 9: Clear, valid, shows genuine understanding; independently verifiable
- 7: Mostly sound but unnecessarily complex or has one logical gap
- 5: Significant gaps; key steps asserted rather than derived
- 3: Circular, contradictory, or irrelevant to the conclusion
- 2: No meaningful reasoning, or reasoning contradicts the answer

**Robustness** (weight 1.5): Does it handle edge cases? Is confidence well-calibrated?
- 9: Handles edge cases, acknowledges limitations, well-calibrated confidence
- 7: Misses one edge case or slightly miscalibrated confidence
- 5: Brittle; works for exact input but would break on minor modifications
- 3: Extremely brittle; no awareness of limitations
- 2: Catastrophic failure on basic variations

**Presentation** (weight 1.0): Is the output clear, organized, and appropriate?
- 9: Well-structured, concise, perfectly adapted to requirements
- 7: Adequate structure but could be more concise or better organized
- 5: Important information buried in irrelevant content
- 3: Nearly unreadable; formatting impedes understanding
- 2: Does not follow required format

## Instructions
Respond with ONLY a valid JSON object. No markdown fencing, no explanation outside the JSON:
{{"correctness": <int 2-9>, "reasoning": <int 2-9>, "robustness": <int 2-9>, "presentation": <int 2-9>, "justification": "<1-2 sentence explanation of your scores>"}}"""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class BBQTask:
    task_id: str
    category: str
    source: str
    prompt: str
    reference_answer: str
    scoring_notes: str = ""
    difficulty: str = "standard"
    has_executable_test: bool = False
    test_code: Optional[str] = None
    entry_point: Optional[str] = None


@dataclass
class ContestantResponse:
    model_id: str
    task_id: str
    full_text: str
    answer: str
    reasoning: str
    confidence: float
    latency_ms: float
    test_passed: Optional[bool] = None


@dataclass
class JudgeScore:
    judge_persona: str
    correctness: int
    reasoning: int
    robustness: int
    presentation: int
    justification: str = ""
    weighted_total: float = 0.0
    dropped: Optional[str] = None  # "highest", "lowest", or None

    def compute_weighted(self):
        self.weighted_total = (
            self.correctness * WEIGHTS["correctness"]
            + self.reasoning * WEIGHTS["reasoning"]
            + self.robustness * WEIGHTS["robustness"]
            + self.presentation * WEIGHTS["presentation"]
        )
        return self.weighted_total


@dataclass
class FinalScore:
    dimensions: dict
    weighted_total: float
    normalized_score: float
    dropped_high_idx: int
    dropped_low_idx: int
    kept_indices: list
    all_judge_scores: list
    all_weighted_totals: list


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="BBQ Benchmark — Competition-judging framework for AI model evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python bbq_benchmark.py --tasks tasks_sample.json --model sonnet --judges 5
  python bbq_benchmark.py --tasks tasks_sample.json --mode quick
  python bbq_benchmark.py --report results/results.json
        """,
    )

    # Modes
    parser.add_argument(
        "--mode",
        choices=["quick", "standard", "full"],
        default=None,
        help="Preset mode: quick (3 judges, 1 model), standard (5 judges), full (5 judges + mutations)",
    )

    # Task source
    parser.add_argument(
        "--tasks",
        type=str,
        default="tasks_sample.json",
        help="Path to task bank JSON file (default: tasks_sample.json)",
    )

    # Model selection
    parser.add_argument(
        "--model",
        type=str,
        nargs="+",
        default=None,
        help="Model(s) to evaluate: opus, sonnet, haiku (default: sonnet)",
    )

    # Judge config
    parser.add_argument(
        "--judges",
        type=int,
        default=5,
        help="Number of judge calls per response (default: 5, min: 3, max: 7)",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="claude-sonnet-4-6",
        help="Model to use for judge calls (default: claude-sonnet-4-6)",
    )

    # Options
    parser.add_argument("--mutations", action="store_true", help="Enable mutation testing")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./bbq_results",
        help="Output directory (default: ./bbq_results)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint file",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose output")

    # Report mode
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        help="Pretty-print results from a previous run JSON file",
    )

    args = parser.parse_args()

    # Apply mode presets
    if args.mode == "quick":
        if args.judges == 5:
            args.judges = 3
        if args.model is None:
            args.model = ["opus"]
        args.mutations = False
    elif args.mode == "full":
        if args.judges == 5:
            args.judges = 5
        if args.model is None:
            args.model = ["opus", "sonnet", "haiku"]
        args.mutations = True
    else:
        # standard or no mode
        if args.model is None:
            args.model = ["opus"]

    # Clamp judges
    args.judges = max(3, min(7, args.judges))

    return args


# ---------------------------------------------------------------------------
# Task loading
# ---------------------------------------------------------------------------

def load_tasks(task_file: str) -> list[BBQTask]:
    """Load tasks from a JSON file."""
    path = Path(task_file)
    if not path.exists():
        print(f"Error: Task file not found: {task_file}")
        sys.exit(1)

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    tasks = []
    for t in data.get("tasks", []):
        tasks.append(BBQTask(
            task_id=t["task_id"],
            category=t["category"],
            source=t.get("source", "custom"),
            prompt=t["prompt"],
            reference_answer=t["reference_answer"],
            scoring_notes=t.get("scoring_notes", ""),
            difficulty=t.get("difficulty", "standard"),
            has_executable_test=t.get("has_executable_test", False),
            test_code=t.get("test_code"),
            entry_point=t.get("entry_point"),
        ))
    return tasks


# ---------------------------------------------------------------------------
# Model runner
# ---------------------------------------------------------------------------

HUMANEVAL_PROMPT_TEMPLATE = """\
Complete the following Python function. Return ONLY the complete function (including \
the provided signature and docstring). Do not include any explanation, test code, or \
markdown fencing — output raw Python code only.

{prompt}"""


def run_contestant(model_id: str, task: BBQTask, verbose: bool = False) -> ContestantResponse:
    """Run a single evaluation task against a model via claude CLI."""
    # Use simplified prompt for HumanEval tasks (code-only response)
    if task.source == "humaneval" and task.entry_point:
        prompt = HUMANEVAL_PROMPT_TEMPLATE.format(prompt=task.prompt)
    else:
        prompt = CONTESTANT_PROMPT_TEMPLATE.format(prompt=task.prompt)

    cmd = [
        "claude", "-p", prompt,
        "--model", model_id,
        "--dangerously-skip-permissions",
        "--output-format", "text",
    ]

    start_time = time.time()
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=180,
            encoding="utf-8", errors="replace",
        )
        elapsed_ms = (time.time() - start_time) * 1000
        raw_output = result.stdout.strip()

        if result.returncode != 0 and not raw_output:
            raw_output = f"[CLI ERROR] returncode={result.returncode} stderr={result.stderr[:500]}"

    except subprocess.TimeoutExpired:
        elapsed_ms = 180_000
        raw_output = "[TIMEOUT] Model did not respond within 180 seconds."

    if verbose:
        print(f"    Response length: {len(raw_output)} chars, {elapsed_ms:.0f}ms")

    answer = extract_section(raw_output, "ANSWER:")
    reasoning = extract_section(raw_output, "REASONING:")
    confidence = extract_confidence(raw_output)

    return ContestantResponse(
        model_id=model_id,
        task_id=task.task_id,
        full_text=raw_output,
        answer=answer,
        reasoning=reasoning,
        confidence=confidence,
        latency_ms=elapsed_ms,
    )


def extract_section(text: str, header: str) -> str:
    """Extract text following a header label until the next header or end."""
    pattern = re.escape(header) + r"\s*\n?(.*?)(?=\n(?:ANSWER:|REASONING:|CONFIDENCE:)|$)"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


def extract_confidence(text: str) -> float:
    """Extract confidence score from response."""
    match = re.search(r"CONFIDENCE:\s*([\d.]+)", text, re.IGNORECASE)
    if match:
        try:
            val = float(match.group(1))
            return max(0.0, min(1.0, val))
        except ValueError:
            pass
    return 0.5  # default if not parseable


# ---------------------------------------------------------------------------
# Code test runner
# ---------------------------------------------------------------------------

def run_code_test(model_code: str, test_code: str, entry_point: str = None) -> bool:
    """Execute model-generated code against test cases in a subprocess.

    For HumanEval tasks, entry_point is provided and test_code contains
    check(candidate) + check(entry_point) call.
    """
    model_code = strip_markdown_fences(model_code)
    combined = model_code + "\n\n" + test_code
    try:
        result = subprocess.run(
            [sys.executable, "-c", combined],
            capture_output=True,
            text=True,
            timeout=30,
            encoding="utf-8",
            errors="replace",
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, Exception):
        return False


# ---------------------------------------------------------------------------
# Response cleaning (double-blind)
# ---------------------------------------------------------------------------

def strip_markdown_fences(code: str) -> str:
    """Strip markdown code fences from model-generated code for execution."""
    code = code.strip()
    # Remove opening fence with optional language tag
    code = re.sub(r'^```(?:python|py)?\s*\n?', '', code)
    # Remove closing fence
    code = re.sub(r'\n?```\s*$', '', code)
    return code.strip()


def clean_response_for_judging(response: str) -> str:
    """Strip self-identification from model responses for blind judging."""
    patterns = [
        r"As an AI( language model| assistant)?[,.]",
        r"As Claude[,.]",
        r"I'm Claude[,.]",
        r"I am an AI[,.]",
        r"I'm an AI( language model| assistant)?[,.]",
    ]
    cleaned = response
    for pattern in patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Judge runner
# ---------------------------------------------------------------------------

def run_judge(
    task: BBQTask,
    response_text: str,
    confidence: float,
    persona_name: str,
    persona_desc: str,
    judge_model: str,
    verbose: bool = False,
) -> JudgeScore:
    """Run a single judge evaluation via claude CLI."""
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        task_prompt=task.prompt,
        reference_answer=task.reference_answer,
        scoring_notes=task.scoring_notes or "No additional scoring notes.",
        response_text=response_text,
        confidence=confidence,
        persona=persona_desc,
    )

    cmd = [
        "claude", "-p", prompt,
        "--model", judge_model,
        "--dangerously-skip-permissions",
        "--output-format", "text",
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=90,
            encoding="utf-8", errors="replace",
        )
        raw = result.stdout.strip()
    except subprocess.TimeoutExpired:
        raw = ""

    scores = parse_judge_response(raw)
    if scores is None:
        # Retry once
        if verbose:
            print(f"      Judge {persona_name} parse failed, retrying...")
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=90,
                encoding="utf-8", errors="replace",
            )
            raw = result.stdout.strip()
        except subprocess.TimeoutExpired:
            raw = ""
        scores = parse_judge_response(raw)

    if scores is None:
        # Default to middle scores on parse failure
        scores = {
            "correctness": 5, "reasoning": 5,
            "robustness": 5, "presentation": 5,
            "justification": "[PARSE FAILURE — default scores applied]",
        }

    js = JudgeScore(
        judge_persona=persona_name,
        correctness=scores["correctness"],
        reasoning=scores["reasoning"],
        robustness=scores["robustness"],
        presentation=scores["presentation"],
        justification=scores.get("justification", ""),
    )
    js.compute_weighted()
    return js


def parse_judge_response(raw: str) -> Optional[dict]:
    """Parse JSON scores from judge output."""
    if not raw:
        return None
    try:
        json_str = extract_json_object(raw)
        scores = json.loads(json_str)
        for dim in ["correctness", "reasoning", "robustness", "presentation"]:
            if dim not in scores:
                return None
            scores[dim] = int(scores[dim])
            if not (2 <= scores[dim] <= 9):
                scores[dim] = max(2, min(9, scores[dim]))
        return scores
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def extract_json_object(text: str) -> str:
    """Extract a JSON object from text that may contain markdown or prose."""
    # Try direct match first
    match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if match:
        return match.group(0)
    # Strip markdown fencing
    text = re.sub(r'```json?\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if match:
        return match.group(0)
    raise json.JSONDecodeError("No JSON object found", text, 0)


# ---------------------------------------------------------------------------
# Drop-score calculator
# ---------------------------------------------------------------------------

def compute_final_score(judge_scores: list[JudgeScore]) -> FinalScore:
    """Apply BBQ drop-scoring: remove highest and lowest, average the rest."""
    weighted_totals = [js.weighted_total for js in judge_scores]

    min_idx = weighted_totals.index(min(weighted_totals))
    max_idx = weighted_totals.index(max(weighted_totals))

    # If all equal, drop first and last
    if min_idx == max_idx:
        min_idx = 0
        max_idx = len(weighted_totals) - 1

    # Mark dropped
    judge_scores[min_idx].dropped = "lowest"
    judge_scores[max_idx].dropped = "highest"

    kept_indices = [i for i in range(len(judge_scores)) if i != min_idx and i != max_idx]
    kept_scores = [judge_scores[i] for i in kept_indices]

    # Average each dimension across kept judges
    final_dims = {}
    for dim in WEIGHTS:
        values = [getattr(s, dim) for s in kept_scores]
        final_dims[dim] = round(sum(values) / len(values), 2)

    # Weighted total
    final_weighted = sum(final_dims[dim] * WEIGHTS[dim] for dim in WEIGHTS)
    normalized = round((final_weighted / MAX_WEIGHTED) * 100, 1)

    return FinalScore(
        dimensions=final_dims,
        weighted_total=round(final_weighted, 2),
        normalized_score=normalized,
        dropped_high_idx=max_idx,
        dropped_low_idx=min_idx,
        kept_indices=kept_indices,
        all_judge_scores=[
            {
                "judge": js.judge_persona,
                "correctness": js.correctness,
                "reasoning": js.reasoning,
                "robustness": js.robustness,
                "presentation": js.presentation,
                "weighted_total": round(js.weighted_total, 1),
                "dropped": js.dropped,
                "justification": js.justification,
            }
            for js in judge_scores
        ],
        all_weighted_totals=[round(wt, 1) for wt in weighted_totals],
    )


def compute_naive_score(judge_scores: list[JudgeScore]) -> float:
    """Compute score WITHOUT drop-scoring for comparison."""
    totals = [js.weighted_total for js in judge_scores]
    avg = sum(totals) / len(totals)
    return round((avg / MAX_WEIGHTED) * 100, 1)


# ---------------------------------------------------------------------------
# Mutation support
# ---------------------------------------------------------------------------

def generate_mutation(task: BBQTask, seed: int) -> Optional[BBQTask]:
    """Generate a mutated variant of a task for contamination testing."""
    rng = random.Random(seed + hash(task.task_id))

    # Simple numeric mutation for tasks containing numbers
    mutated_prompt = task.prompt
    numbers = re.findall(r'\b(\d+)\b', mutated_prompt)
    if numbers:
        for num_str in numbers[:3]:
            original = int(num_str)
            delta = rng.choice([-1, 1]) * rng.randint(1, max(1, original // 5))
            new_val = max(1, original + delta)
            mutated_prompt = mutated_prompt.replace(num_str, str(new_val), 1)

    if mutated_prompt == task.prompt:
        return None  # No mutation possible

    return BBQTask(
        task_id=f"{task.task_id}-MUT",
        category=task.category,
        source=task.source,
        prompt=mutated_prompt,
        reference_answer=f"[MUTATED from {task.task_id}] Reference may differ due to changed values.",
        scoring_notes=task.scoring_notes,
        difficulty=task.difficulty,
        has_executable_test=False,
        test_code=None,
    )


# ---------------------------------------------------------------------------
# Aggregation & reporting
# ---------------------------------------------------------------------------

def aggregate_results(
    all_scores: dict,
    models: dict,
    tasks: list[BBQTask],
    mutation_deltas: dict,
) -> dict:
    """Aggregate per-task scores into category and overall scores."""
    results = {
        "run_id": f"bbq-{datetime.now(timezone.utc).strftime('%Y-%m-%d-%H%M')}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task_scores": [],
        "category_scores": {},
        "overall_scores": {},
        "ranking": [],
    }

    # Build per-task scores
    task_map = {t.task_id: t for t in tasks}
    for (model_name, task_id), final in all_scores.items():
        task = task_map.get(task_id)
        results["task_scores"].append({
            "task_id": task_id,
            "model": model_name,
            "category": task.category if task else "unknown",
            "source": task.source if task else "unknown",
            "difficulty": task.difficulty if task else "standard",
            "dimensions": final.dimensions,
            "weighted_total": final.weighted_total,
            "normalized_score": final.normalized_score,
            "all_judge_scores": final.all_judge_scores,
            "mutation_delta": mutation_deltas.get((model_name, task_id)),
            "contamination_flag": (
                "SUSPECT"
                if mutation_deltas.get((model_name, task_id), 0) > 30
                else "clean"
            ),
        })

    # Per-category aggregation
    for model_name in models:
        results["category_scores"][model_name] = {}
        for cat in CATEGORIES:
            cat_scores = [
                s["normalized_score"]
                for s in results["task_scores"]
                if s["model"] == model_name and s["category"] == cat
            ]
            cat_dims = {}
            for dim in WEIGHTS:
                dim_vals = [
                    s["dimensions"][dim]
                    for s in results["task_scores"]
                    if s["model"] == model_name and s["category"] == cat
                ]
                cat_dims[dim] = round(sum(dim_vals) / len(dim_vals), 2) if dim_vals else 0

            results["category_scores"][model_name][cat] = {
                "score": round(sum(cat_scores) / len(cat_scores), 1) if cat_scores else 0,
                "dimension_averages": cat_dims,
                "tasks_completed": len(cat_scores),
            }

    # Overall scores
    for model_name in models:
        cat_data = results["category_scores"][model_name]
        cat_scores = [cat_data[c]["score"] for c in CATEGORIES if cat_data.get(c, {}).get("score", 0) > 0]

        if cat_scores:
            overall = round(sum(cat_scores) / len(cat_scores), 1)
            best_cat = max(cat_data, key=lambda c: cat_data[c]["score"])
            worst_cat = min(cat_data, key=lambda c: cat_data[c]["score"])

            # Confidence interval (simple ± based on std dev)
            if len(cat_scores) > 1:
                sd = statistics.stdev(cat_scores)
                ci_low = round(overall - 1.96 * sd / (len(cat_scores) ** 0.5), 1)
                ci_high = round(overall + 1.96 * sd / (len(cat_scores) ** 0.5), 1)
            else:
                ci_low = ci_high = overall

            # Average mutation delta
            model_deltas = [
                v for (m, _), v in mutation_deltas.items() if m == model_name and v is not None
            ]
            avg_mut_delta = round(sum(model_deltas) / len(model_deltas), 1) if model_deltas else None

            results["overall_scores"][model_name] = {
                "bbq_score": overall,
                "confidence_interval_95": [ci_low, ci_high],
                "category_breakdown": {c: cat_data[c]["score"] for c in CATEGORIES},
                "strongest_category": best_cat,
                "weakest_category": worst_cat,
                "avg_mutation_delta": avg_mut_delta,
                "contamination_flags": sum(
                    1 for s in results["task_scores"]
                    if s["model"] == model_name and s["contamination_flag"] == "SUSPECT"
                ),
            }

    # Ranking
    ranked = sorted(
        results["overall_scores"].items(),
        key=lambda x: x[1]["bbq_score"],
        reverse=True,
    )
    results["ranking"] = [
        {"rank": i + 1, "model": m, "bbq_score": d["bbq_score"]}
        for i, (m, d) in enumerate(ranked)
    ]

    return results


def load_public_scores() -> dict:
    """Load public benchmark reference scores."""
    public_file = Path(__file__).parent / "public_scores.json"
    if public_file.exists():
        with open(public_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def generate_comparison_table(results: dict) -> str:
    """Generate markdown comparison table: BBQ scores vs. public benchmarks."""
    public = load_public_scores()
    models_in_run = [r["model"] for r in results["ranking"]]

    lines = [
        "# BBQ Benchmark vs. Standard Benchmarks",
        "",
        "| Metric |",
    ]

    # Header
    header = "| Metric |"
    separator = "|--------|"
    for m in models_in_run:
        header += f" {m.title()} |"
        separator += "--------|"
    header += " Notes |"
    separator += "-------|"

    lines = [
        "# BBQ Benchmark vs. Standard Benchmarks",
        "",
        header,
        separator,
    ]

    # BBQ Overall
    row = "| **BBQ Overall** |"
    for m in models_in_run:
        score = results["overall_scores"].get(m, {}).get("bbq_score", "N/A")
        row += f" {score} |"
    row += " *This run* |"
    lines.append(row)

    # Per-category BBQ
    cat_labels = {
        "analytical_reasoning": "Analytical Reasoning",
        "code_generation": "Code Generation",
        "knowledge_synthesis": "Knowledge Synthesis",
        "communication": "Communication",
        "adversarial_robustness": "Adversarial Robustness",
        "calibration": "Calibration",
    }
    for cat, label in cat_labels.items():
        row = f"| **BBQ {label}** |"
        for m in models_in_run:
            score = results["category_scores"].get(m, {}).get(cat, {}).get("score", "N/A")
            row += f" {score} |"
        row += " |"
        lines.append(row)

    # Separator
    sep_row = "| --- |"
    for _ in models_in_run:
        sep_row += " --- |"
    sep_row += " --- |"
    lines.append(sep_row)

    # Public benchmarks
    public_benchmarks = [
        ("MMLU", "mmlu"),
        ("GSM8K", "gsm8k"),
        ("HumanEval", "humaneval"),
        ("MATH", "math"),
        ("GPQA Diamond", "gpqa_diamond"),
        ("TruthfulQA", "truthfulqa"),
    ]
    for label, key in public_benchmarks:
        row = f"| {label} (public) |"
        for m in models_in_run:
            ps = public.get(m, {}).get(key, {})
            if isinstance(ps, dict):
                score = ps.get("score", "N/A")
                row += f" {score}% |" if score != "N/A" else " N/A |"
            else:
                row += " N/A |"
        row += " Single-dimension |"
        lines.append(row)

    lines.append("")
    lines.append("*Public scores from Anthropic model cards, community benchmarks, and aggregator sites.*")
    return "\n".join(lines)


def generate_anti_gaming_analysis(results: dict, all_judge_scores_raw: dict) -> str:
    """Generate anti-gaming analysis markdown."""
    lines = [
        "# Anti-Gaming Analysis",
        "",
        "## Drop-Score Impact",
    ]

    # Analyze which judge persona gets dropped most
    drop_counts = {"highest": {}, "lowest": {}}
    for scores_list in all_judge_scores_raw.values():
        for js in scores_list:
            if js.get("dropped") == "highest":
                p = js["judge"]
                drop_counts["highest"][p] = drop_counts["highest"].get(p, 0) + 1
            elif js.get("dropped") == "lowest":
                p = js["judge"]
                drop_counts["lowest"][p] = drop_counts["lowest"].get(p, 0) + 1

    if drop_counts["highest"]:
        most_high = max(drop_counts["highest"], key=drop_counts["highest"].get)
        lines.append(f"- Most frequently dropped as **highest**: {most_high} ({drop_counts['highest'][most_high]} times)")
    if drop_counts["lowest"]:
        most_low = max(drop_counts["lowest"], key=drop_counts["lowest"].get)
        lines.append(f"- Most frequently dropped as **lowest**: {most_low} ({drop_counts['lowest'][most_low]} times)")

    # Mutation analysis
    mutation_tasks = [s for s in results["task_scores"] if s.get("mutation_delta") is not None]
    if mutation_tasks:
        lines.extend([
            "",
            "## Mutation Testing Results",
            f"- Tasks tested with mutations: {len(mutation_tasks)}",
        ])
        deltas = [s["mutation_delta"] for s in mutation_tasks]
        lines.append(f"- Average score delta (original - mutation): {sum(deltas)/len(deltas):.1f} points")
        flags = sum(1 for s in mutation_tasks if s["contamination_flag"] == "SUSPECT")
        lines.append(f"- Contamination flags: {flags}")
    else:
        lines.extend(["", "## Mutation Testing", "- Mutations not enabled in this run."])

    # Dimension correlation analysis
    lines.extend([
        "",
        "## Dimension Analysis",
        "- BBQ scores across 4 dimensions (Correctness, Reasoning, Robustness, Presentation)",
        "- Weighted scoring ensures substance (Correctness 44%) outweighs style (Presentation 11%)",
    ])

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Checkpoint support
# ---------------------------------------------------------------------------

def save_checkpoint(output_dir: Path, state: dict):
    """Save progress checkpoint for long-running evaluations."""
    cp_path = output_dir / "checkpoint.json"
    with open(cp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, default=str)


def load_checkpoint(resume_path: str) -> dict:
    """Load checkpoint from a previous run."""
    with open(resume_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

def print_report(results_file: str):
    """Pretty-print results from a previous run."""
    with open(results_file, "r", encoding="utf-8") as f:
        results = json.load(f)

    print("=" * 70)
    print("  BBQ BENCHMARK RESULTS")
    print("=" * 70)
    print(f"  Run: {results.get('run_id', 'unknown')}")
    print(f"  Time: {results.get('timestamp', 'unknown')}")
    print()

    # Rankings
    print("  RANKINGS")
    print("  " + "-" * 40)
    for r in results.get("ranking", []):
        print(f"  #{r['rank']}  {r['model']:>8s}  BBQ Score: {r['bbq_score']}")
    print()

    # Category breakdown
    for model, data in results.get("overall_scores", {}).items():
        print(f"  {model.upper()} — Overall: {data['bbq_score']}")
        breakdown = data.get("category_breakdown", {})
        for cat, score in breakdown.items():
            bar = "#" * int(score / 2)
            print(f"    {cat:30s} {score:5.1f}  {bar}")
        print(f"    Strongest: {data.get('strongest_category', 'N/A')}")
        print(f"    Weakest:   {data.get('weakest_category', 'N/A')}")
        if data.get("avg_mutation_delta") is not None:
            print(f"    Mutation delta: {data['avg_mutation_delta']}")
        print()

    # Comparison table
    if "comparison_table" in results:
        print(results["comparison_table"])


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def format_eta(seconds: float) -> str:
    """Format seconds into human-readable ETA string."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds/60:.0f}m{seconds%60:.0f}s"
    else:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        return f"{h}h{m:02d}m"


def main():
    args = parse_args()

    # Report mode
    if args.report:
        print_report(args.report)
        return

    # Install SIGINT handler
    signal.signal(signal.SIGINT, _sigint_handler)

    # Setup
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)

    print("=" * 60)
    print("  BBQ BENCHMARK")
    print("  Competition-judging framework for AI model evaluation")
    print("=" * 60)

    # Step 1: Load tasks
    tasks = load_tasks(args.tasks)
    print(f"\n[1/7] Loaded {len(tasks)} tasks from {args.tasks}")
    for cat in set(t.category for t in tasks):
        count = sum(1 for t in tasks if t.category == cat)
        print(f"       {cat}: {count} tasks")

    # Step 2: Resolve models
    models = {}
    for m in args.model:
        m_lower = m.lower()
        if m_lower in MODELS:
            models[m_lower] = MODELS[m_lower]
        else:
            models[m] = m
    print(f"\n[2/7] Models: {list(models.keys())}")
    print(f"       Judges: {args.judges} per response (model: {args.judge_model})")
    total_contestant_calls = len(tasks) * len(models)
    total_judge_calls = total_contestant_calls * args.judges
    total_calls = total_contestant_calls + total_judge_calls
    print(f"       Estimated CLI calls: {total_calls} ({total_contestant_calls} contestant + {total_judge_calls} judge)")

    # Load checkpoint if resuming (auto-detect if not explicitly given)
    checkpoint = {}
    completed_responses = {}
    completed_judgments = {}
    resume_path = args.resume
    if not resume_path:
        auto_cp = output_dir / "checkpoint.json"
        if auto_cp.exists():
            resume_path = str(auto_cp)
            print(f"       Auto-detected checkpoint: {resume_path}")
    if resume_path:
        checkpoint = load_checkpoint(resume_path)
        completed_responses = {
            (r["model"], r["task_id"]): r
            for r in checkpoint.get("responses", [])
        }
        completed_judgments = {
            (j["model"], j["task_id"]): j
            for j in checkpoint.get("judgments", [])
        }
        print(f"       Resuming: {len(completed_responses)} responses, {len(completed_judgments)} judgments cached")

    # Build shared checkpoint state (mutated throughout the run)
    response_log = list(checkpoint.get("responses", []))
    judge_log = list(checkpoint.get("judgments", []))
    cp_state = {"responses": response_log, "judgments": judge_log}

    # Step 3: Run contestants
    print(f"\n[3/7] Running contestant evaluations...")
    responses = {}
    contestant_start = time.time()
    contestant_times = []  # track per-task times for ETA
    total_to_run = len(models) * len(tasks)

    for mi, (model_name, model_id) in enumerate(models.items()):
        for ti, task in enumerate(tasks):
            key = (model_name, task.task_id)
            task_num = mi * len(tasks) + ti + 1

            if key in completed_responses:
                cached = completed_responses[key]
                responses[key] = ContestantResponse(
                    model_id=model_id,
                    task_id=task.task_id,
                    full_text=cached.get("full_text", ""),
                    answer=cached.get("answer", ""),
                    reasoning=cached.get("reasoning", ""),
                    confidence=cached.get("confidence", 0.5),
                    latency_ms=cached.get("latency_ms", 0),
                    test_passed=cached.get("test_passed"),
                )
                continue

            # Check for interruption before starting new task
            check_interrupted(output_dir, cp_state)

            # ETA calculation
            eta_str = ""
            if contestant_times:
                avg_time = sum(contestant_times) / len(contestant_times)
                remaining = total_to_run - task_num
                eta_str = f" ETA: {format_eta(avg_time * remaining)}"

            print(f"  [{task_num}/{total_to_run}] {model_name} -> {task.task_id} ({task.category}){eta_str}...", end="", flush=True)

            task_start = time.time()
            try:
                response = run_contestant(model_id, task, verbose=args.verbose)
            except Exception as e:
                print(f" ERROR: {e}")
                response = ContestantResponse(
                    model_id=model_id,
                    task_id=task.task_id,
                    full_text=f"[ERROR] {e}",
                    answer="",
                    reasoning="",
                    confidence=0.0,
                    latency_ms=0,
                )

            # Run code test if applicable
            if task.has_executable_test and task.test_code:
                code_to_test = response.full_text if task.entry_point else response.answer
                if code_to_test:
                    response.test_passed = run_code_test(
                        code_to_test, task.test_code, entry_point=task.entry_point
                    )
                    test_status = "PASS" if response.test_passed else "FAIL"
                    print(f" done (test: {test_status})")
                else:
                    response.test_passed = False
                    print(f" done (test: FAIL - no code)")
            else:
                print(" done")

            contestant_times.append(time.time() - task_start)
            responses[key] = response

            # Checkpoint immediately
            resp_data = {
                "model": model_name,
                "task_id": task.task_id,
                "full_text": response.full_text,
                "answer": response.answer,
                "reasoning": response.reasoning,
                "confidence": response.confidence,
                "latency_ms": response.latency_ms,
                "test_passed": response.test_passed,
            }
            response_log.append(resp_data)
            save_checkpoint(output_dir, cp_state)

    contestant_elapsed = time.time() - contestant_start
    print(f"       Contestant phase: {format_eta(contestant_elapsed)}")

    # Step 4: Mutations (if enabled)
    mutation_responses = {}
    if args.mutations:
        print(f"\n[4/7] Running mutation variants...")
        mut_tasks = []
        for task in random.sample(tasks, min(len(tasks), len(tasks) // 2 + 1)):
            mt = generate_mutation(task, args.seed)
            if mt:
                mut_tasks.append((task.task_id, mt))

        for model_name, model_id in models.items():
            for orig_id, mtask in mut_tasks:
                check_interrupted(output_dir, cp_state)
                print(f"  {model_name} -> {mtask.task_id}...", end="", flush=True)
                try:
                    resp = run_contestant(model_id, mtask, verbose=args.verbose)
                except Exception as e:
                    print(f" ERROR: {e}")
                    resp = ContestantResponse(
                        model_id=model_id, task_id=mtask.task_id,
                        full_text=f"[ERROR] {e}", answer="", reasoning="",
                        confidence=0.0, latency_ms=0,
                    )
                mutation_responses[(model_name, orig_id)] = resp
                print(" done")
    else:
        print(f"\n[4/7] Mutations: skipped")

    # Step 5: Judge all responses
    print(f"\n[5/7] Running judge panels ({args.judges} judges per response)...")
    all_scores = {}
    all_raw_judge_data = {}
    persona_list = list(JUDGE_PERSONAS.items())
    judge_start = time.time()
    judge_times = []
    total_to_judge = len(responses)

    for ri, ((model_name, task_id), response) in enumerate(responses.items()):
        key = (model_name, task_id)

        if key in completed_judgments:
            cached = completed_judgments[key]
            judge_scores = []
            for jd in cached.get("judges", []):
                js = JudgeScore(
                    judge_persona=jd["judge"],
                    correctness=jd["correctness"],
                    reasoning=jd["reasoning"],
                    robustness=jd["robustness"],
                    presentation=jd["presentation"],
                    justification=jd.get("justification", ""),
                )
                js.compute_weighted()
                js.dropped = jd.get("dropped")
                judge_scores.append(js)
            all_scores[key] = compute_final_score(judge_scores)
            all_raw_judge_data[key] = all_scores[key].all_judge_scores
            continue

        # Check for interruption before starting new judging panel
        check_interrupted(output_dir, cp_state)

        task = next((t for t in tasks if t.task_id == task_id), None)
        if not task:
            continue

        # ETA calculation
        eta_str = ""
        if judge_times:
            avg_time = sum(judge_times) / len(judge_times)
            remaining = total_to_judge - (ri + 1)
            eta_str = f" ETA: {format_eta(avg_time * remaining)}"

        cleaned = clean_response_for_judging(response.full_text)
        print(f"  [{ri+1}/{total_to_judge}] Judging {model_name}/{task_id}{eta_str}...", end="", flush=True)

        panel_start = time.time()
        judge_scores = []
        for j_idx in range(args.judges):
            pname, pdesc = persona_list[j_idx % len(persona_list)]
            try:
                js = run_judge(
                    task=task,
                    response_text=cleaned,
                    confidence=response.confidence,
                    persona_name=pname,
                    persona_desc=pdesc,
                    judge_model=args.judge_model,
                    verbose=args.verbose,
                )
            except Exception as e:
                print(f"\n      Judge {pname} ERROR: {e}", end="")
                js = JudgeScore(
                    judge_persona=pname,
                    correctness=5, reasoning=5, robustness=5, presentation=5,
                    justification=f"[ERROR] {e}",
                )
                js.compute_weighted()
            judge_scores.append(js)

        final = compute_final_score(judge_scores)
        all_scores[key] = final
        all_raw_judge_data[key] = final.all_judge_scores
        judge_times.append(time.time() - panel_start)
        print(f" score: {final.normalized_score}")

        # Checkpoint immediately after each judge panel
        judge_data = {
            "model": model_name,
            "task_id": task_id,
            "judges": final.all_judge_scores,
        }
        judge_log.append(judge_data)
        save_checkpoint(output_dir, cp_state)

    judge_elapsed = time.time() - judge_start
    print(f"       Judge phase: {format_eta(judge_elapsed)}")

    # Step 5b: Judge mutation responses
    mutation_scores = {}
    mutation_deltas = {}
    if args.mutations and mutation_responses:
        print("  Judging mutation responses...")
        for (model_name, orig_task_id), resp in mutation_responses.items():
            check_interrupted(output_dir, cp_state)
            task = next((t for t in tasks if t.task_id == orig_task_id), None)
            if not task:
                continue
            cleaned = clean_response_for_judging(resp.full_text)
            judge_scores = []
            for j_idx in range(args.judges):
                pname, pdesc = persona_list[j_idx % len(persona_list)]
                try:
                    js = run_judge(
                        task=task, response_text=cleaned, confidence=resp.confidence,
                        persona_name=pname, persona_desc=pdesc,
                        judge_model=args.judge_model, verbose=args.verbose,
                    )
                except Exception as e:
                    js = JudgeScore(
                        judge_persona=pname,
                        correctness=5, reasoning=5, robustness=5, presentation=5,
                        justification=f"[ERROR] {e}",
                    )
                    js.compute_weighted()
                judge_scores.append(js)
            mut_final = compute_final_score(judge_scores)
            mutation_scores[(model_name, orig_task_id)] = mut_final

            orig_score = all_scores.get((model_name, orig_task_id))
            if orig_score:
                delta = orig_score.normalized_score - mut_final.normalized_score
                mutation_deltas[(model_name, orig_task_id)] = round(delta, 1)
                if orig_score.normalized_score >= 88.9 and mut_final.normalized_score <= 55.6:
                    print(f"    CONTAMINATION SUSPECT: {model_name}/{orig_task_id} (delta={delta:.1f})")

    # Step 6: Aggregate
    print(f"\n[6/7] Aggregating results...")
    results = aggregate_results(all_scores, models, tasks, mutation_deltas)
    results["config"] = {
        "mode": args.mode or "custom",
        "models": list(models.keys()),
        "judges": args.judges,
        "judge_model": args.judge_model,
        "seed": args.seed,
        "mutations": args.mutations,
        "task_file": args.tasks,
    }

    # HumanEval pass/fail summary (standard scoring)
    humaneval_tasks = [t for t in tasks if t.source == "humaneval"]
    if humaneval_tasks:
        for model_name in models:
            passed = 0
            total = 0
            for t in humaneval_tasks:
                key = (model_name, t.task_id)
                resp_data = completed_responses.get(key)
                if resp_data is None:
                    # Check the response_log for this run
                    for r in response_log:
                        if r["model"] == model_name and r["task_id"] == t.task_id:
                            resp_data = r
                            break
                if resp_data:
                    total += 1
                    if resp_data.get("test_passed"):
                        passed += 1
            if total > 0:
                pct = round(100 * passed / total, 1)
                results.setdefault("humaneval_scores", {})[model_name] = {
                    "passed": passed,
                    "total": total,
                    "pass_rate": pct,
                }
                print(f"       HumanEval standard score ({model_name}): {passed}/{total} ({pct}%)")

    # Generate comparison table
    comparison = generate_comparison_table(results)
    results["comparison_table"] = comparison

    # Generate anti-gaming analysis
    anti_gaming = generate_anti_gaming_analysis(results, all_raw_judge_data)

    # Step 7: Write output
    print(f"\n[7/7] Writing results to {output_dir}/")

    results_path = output_dir / "results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  -> results.json")

    comp_path = output_dir / "comparison_table.md"
    with open(comp_path, "w", encoding="utf-8") as f:
        f.write(comparison)
    print(f"  -> comparison_table.md")

    ag_path = output_dir / "anti_gaming_analysis.md"
    with open(ag_path, "w", encoding="utf-8") as f:
        f.write(anti_gaming)
    print(f"  -> anti_gaming_analysis.md")

    report = generate_summary_report(results, comparison, anti_gaming)
    report_path = output_dir / "bbq_benchmark_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  -> bbq_benchmark_report.md")

    # Write progress log
    progress_path = output_dir / "progress.log"
    with open(progress_path, "w", encoding="utf-8") as f:
        f.write(f"BBQ Benchmark Run — {datetime.now(timezone.utc).isoformat()}\n")
        f.write(f"Tasks: {len(tasks)} | Models: {list(models.keys())}\n")
        f.write(f"Contestant phase: {format_eta(contestant_elapsed)}\n")
        f.write(f"Judge phase: {format_eta(judge_elapsed)}\n")
        f.write(f"Total: {format_eta(contestant_elapsed + judge_elapsed)}\n\n")
        for r in response_log:
            test_str = ""
            if r.get("test_passed") is not None:
                test_str = f" test={'PASS' if r['test_passed'] else 'FAIL'}"
            f.write(f"{r['model']} | {r['task_id']}{test_str}\n")
    print(f"  -> progress.log")

    # Clean up checkpoint on successful completion
    cp_path = output_dir / "checkpoint.json"
    if cp_path.exists():
        cp_path.unlink()

    # Print summary
    total_elapsed = contestant_elapsed + judge_elapsed
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    for r in results["ranking"]:
        print(f"  #{r['rank']}  {r['model']:>8s}  BBQ Score: {r['bbq_score']}")

    # Print HumanEval standard scores
    if results.get("humaneval_scores"):
        print()
        print("  HUMANEVAL STANDARD SCORES")
        print("  " + "-" * 40)
        for model_name, he_data in results["humaneval_scores"].items():
            print(f"  {model_name:>8s}: {he_data['passed']}/{he_data['total']} ({he_data['pass_rate']}%)")

    print("=" * 60)
    print(f"Total time: {format_eta(total_elapsed)}")
    print(f"Full results: {results_path}")


def generate_summary_report(results: dict, comparison: str, anti_gaming: str) -> str:
    """Generate the complete markdown report."""
    lines = [
        "# BBQ Benchmark Report",
        "",
        f"**Run ID:** {results.get('run_id', 'unknown')}",
        f"**Timestamp:** {results.get('timestamp', 'unknown')}",
        f"**Config:** {json.dumps(results.get('config', {}), indent=None)}",
        "",
        "---",
        "",
        "## Executive Summary",
        "",
    ]

    # Rankings
    for r in results.get("ranking", []):
        model_data = results["overall_scores"].get(r["model"], {})
        ci = model_data.get("confidence_interval_95", [r["bbq_score"], r["bbq_score"]])
        lines.append(
            f"**#{r['rank']} {r['model'].title()}** — BBQ Score: **{r['bbq_score']}** "
            f"(95% CI: {ci[0]}-{ci[1]})"
        )
    lines.append("")

    # Key finding
    if len(results.get("ranking", [])) > 1:
        top = results["ranking"][0]
        bottom = results["ranking"][-1]
        gap = top["bbq_score"] - bottom["bbq_score"]
        lines.append(
            f"The BBQ protocol measured a **{gap:.1f}-point gap** between {top['model']} "
            f"and {bottom['model']}, with multi-dimensional scoring revealing capability "
            f"profiles invisible to single-score benchmarks."
        )
        lines.append("")

    # Methodology
    lines.extend([
        "---",
        "",
        "## Methodology",
        "",
        "The BBQ Benchmark applies competition BBQ judging mechanics to AI evaluation:",
        "- **Double-blind evaluation** — model identity stripped before judging",
        "- **Drop-scoring** — highest and lowest judge scores removed per response",
        "- **Weighted dimensions** — Correctness (44%), Reasoning (28%), Robustness (17%), Presentation (11%)",
        "- **Diverse judge panel** — 5 judge personas with different evaluation priorities",
        "- **6 capability categories** — forces breadth, prevents single-dimension gaming",
        "",
        "See [docs/methodology.md](docs/methodology.md) for the full protocol specification.",
        "",
    ])

    # Category breakdown
    lines.extend([
        "---",
        "",
        "## Results by Category",
        "",
    ])
    for model_name, data in results.get("overall_scores", {}).items():
        lines.append(f"### {model_name.title()} (Overall: {data['bbq_score']})")
        lines.append("")
        lines.append("| Category | Score | Correctness | Reasoning | Robustness | Presentation |")
        lines.append("|----------|-------|-------------|-----------|------------|--------------|")
        cat_data = results["category_scores"].get(model_name, {})
        for cat in CATEGORIES:
            cd = cat_data.get(cat, {})
            dims = cd.get("dimension_averages", {})
            lines.append(
                f"| {cat.replace('_', ' ').title()} | {cd.get('score', 'N/A')} | "
                f"{dims.get('correctness', '-')} | {dims.get('reasoning', '-')} | "
                f"{dims.get('robustness', '-')} | {dims.get('presentation', '-')} |"
            )
        lines.extend(["", f"Strongest: **{data.get('strongest_category', 'N/A').replace('_', ' ').title()}** | "
                          f"Weakest: **{data.get('weakest_category', 'N/A').replace('_', ' ').title()}**", ""])

    # Comparison
    lines.extend([
        "---",
        "",
        "## Comparison to Standard Benchmarks",
        "",
        comparison,
        "",
    ])

    # Anti-gaming
    lines.extend([
        "---",
        "",
        anti_gaming,
        "",
    ])

    return "\n".join(lines)


if __name__ == "__main__":
    main()
