#!/usr/bin/env python3
"""
Convert OpenAI HumanEval dataset to Smokehouse Eval (BBQ) task format.

Downloads the dataset from GitHub if not cached locally, then converts
each problem into the BBQ task JSON schema.

Usage:
    python convert_humaneval.py
    python convert_humaneval.py --output tasks_humaneval.json
"""

import gzip
import json
import os
import sys
import urllib.request

HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
CACHE_GZ = "humaneval_raw.jsonl.gz"
CACHE_FILE = "humaneval_raw.jsonl"


def download_humaneval():
    """Download HumanEval JSONL.gz if not cached, decompress, parse."""
    if os.path.exists(CACHE_FILE):
        print(f"Using cached {CACHE_FILE}")
    else:
        if not os.path.exists(CACHE_GZ):
            print(f"Downloading from {HUMANEVAL_URL}...")
            urllib.request.urlretrieve(HUMANEVAL_URL, CACHE_GZ)
            print(f"Saved to {CACHE_GZ}")
        print("Decompressing...")
        with gzip.open(CACHE_GZ, "rt", encoding="utf-8") as gz:
            with open(CACHE_FILE, "w", encoding="utf-8") as out:
                out.write(gz.read())

    problems = []
    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                problems.append(json.loads(line))
    print(f"Loaded {len(problems)} problems")
    return problems


def convert_problem(p):
    """Convert a single HumanEval problem to BBQ task format."""
    task_id = p["task_id"].replace("/", "-")  # "HumanEval/0" -> "HumanEval-0"
    prompt = p["prompt"]
    canonical = p.get("canonical_solution", "")
    test_code = p.get("test", "")
    entry_point = p.get("entry_point", "")

    # Build the contestant prompt: give the function signature and docstring,
    # ask them to complete it
    task_prompt = (
        f"Complete the following Python function. Return ONLY the function body "
        f"(the code that goes inside the function). Do not repeat the signature.\n\n"
        f"```python\n{prompt}```"
    )

    # Reference answer is the canonical solution
    reference_answer = f"```python\n{prompt}{canonical}```"

    # Scoring notes
    scoring_notes = (
        f"Entry point: {entry_point}. "
        f"The solution must be a valid Python function body that completes the given signature. "
        f"Test with the provided test harness. Correctness is paramount — "
        f"partial solutions that pass some tests score higher than solutions that pass none."
    )

    # Build executable test: combine signature + solution + test harness
    full_test = f"{prompt}{{SOLUTION}}\n\n{test_code}\n\ncheck({entry_point})\n"

    return {
        "task_id": task_id,
        "category": "code_generation",
        "source": "humaneval",
        "difficulty": "standard",
        "prompt": task_prompt,
        "reference_answer": reference_answer,
        "scoring_notes": scoring_notes,
        "has_executable_test": True,
        "test_code": full_test,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Convert HumanEval to BBQ format")
    parser.add_argument("--output", default="tasks_humaneval.json", help="Output file")
    args = parser.parse_args()

    problems = download_humaneval()
    tasks = [convert_problem(p) for p in problems]

    output = {
        "description": "OpenAI HumanEval benchmark (164 tasks) converted to Smokehouse Eval format",
        "version": "1.0",
        "source": "https://github.com/openai/human-eval",
        "tasks": tasks,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"Wrote {len(tasks)} tasks to {args.output}")


if __name__ == "__main__":
    main()
