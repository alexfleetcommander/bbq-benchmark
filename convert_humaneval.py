#!/usr/bin/env python3
"""
Convert the OpenAI HumanEval JSONL dataset to BBQ Benchmark task format.

Usage:
    python convert_humaneval.py --input HumanEval.jsonl --output tasks_humaneval.json

The HumanEval dataset contains 164 Python programming tasks. Each has:
- task_id: e.g., "HumanEval/0"
- prompt: function signature + docstring (model must complete)
- canonical_solution: reference implementation
- test: unit test code with check(candidate) function
- entry_point: function name to test

This converter produces a tasks_humaneval.json in BBQ format where:
- Each task uses category "code_generation"
- The prompt asks the model to complete the function
- test_code contains the full executable test (test + check call)
- entry_point is preserved for the test runner
- has_executable_test is True for all tasks
"""

import argparse
import json
import sys
from pathlib import Path


def convert_humaneval_task(he_task: dict, index: int) -> dict:
    """Convert a single HumanEval task to BBQ format."""
    task_id = he_task["task_id"]  # e.g., "HumanEval/0"
    entry_point = he_task["entry_point"]
    prompt = he_task["prompt"]
    canonical = he_task["canonical_solution"]
    test_code_raw = he_task["test"]

    # Build the BBQ prompt: ask the model to complete the function
    bbq_prompt = (
        f"Complete the following Python function. Return ONLY the complete function "
        f"implementation (including the signature and docstring provided). Do not include "
        f"test code or example usage.\n\n```python\n{prompt}```"
    )

    # Build executable test code:
    # The HumanEval test defines check(candidate) which calls candidate with test inputs.
    # We need to append check(entry_point) to actually run the tests.
    executable_test = test_code_raw.rstrip() + f"\n\ncheck({entry_point})\n"

    # Reference answer is the canonical solution (for judge context)
    reference = f"```python\n{prompt}{canonical}```"

    return {
        "task_id": task_id,
        "category": "code_generation",
        "source": "humaneval",
        "difficulty": "standard",
        "prompt": bbq_prompt,
        "reference_answer": reference,
        "scoring_notes": (
            f"This is HumanEval task {task_id}. The model must complete the function "
            f"`{entry_point}`. Correctness is determined by whether the code passes all "
            f"unit tests. Judges should weight Correctness heavily — a solution that "
            f"passes tests is substantially correct regardless of style."
        ),
        "has_executable_test": True,
        "test_code": executable_test,
        "entry_point": entry_point,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Convert HumanEval JSONL to BBQ task format"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default="HumanEval.jsonl",
        help="Path to HumanEval JSONL file (default: HumanEval.jsonl)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="tasks_humaneval.json",
        help="Output BBQ task file (default: tasks_humaneval.json)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Read JSONL
    tasks = []
    with open(input_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            he_task = json.loads(line)
            bbq_task = convert_humaneval_task(he_task, i)
            tasks.append(bbq_task)

    # Write BBQ format
    output = {
        "description": (
            f"HumanEval benchmark — {len(tasks)} Python programming tasks "
            f"converted from OpenAI's HumanEval dataset for BBQ evaluation."
        ),
        "version": "1.0",
        "source": "https://github.com/openai/human-eval",
        "tasks": tasks,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Converted {len(tasks)} HumanEval tasks -> {args.output}")


if __name__ == "__main__":
    main()
