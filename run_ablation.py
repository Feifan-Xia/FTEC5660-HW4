"""Run the public ablation variants and save their metrics and result files."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path


VARIANTS = ["b0", "v1", "v2", "v3", "final"]
METRICS = {
    "tables": r"Task 1\.1 table_to_text: ([\d.]+)%",
    "chunks": r"Task 1\.2 chunk_document: ([\d.]+)% of the documents pass",
    "parse": r"Task 2\.2 parse_query fields right: ([\d.]+)%",
    "recall": r"Task 2\.3 retrieval recall@\d+ on answerable questions: ([\d.]+)%",
    "kept": r"answerable questions with chunks: ([\d.]+)%",
    "rejected": r"unanswerable questions with \[\]: ([\d.]+)%",
    "accuracy": r"Task 4\s+answer accuracy: ([\d.]+)%",
    "total": r"Total\s+([\d.]+) /",
    "seconds": r"Time: ([\d.]+)s",
}


def extract(text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for name, pattern in METRICS.items():
        match = re.search(pattern, text)
        values[name] = float(match.group(1)) if match else -1.0
    return values


def main() -> None:
    evaluation = Path("evaluation")
    evaluation.mkdir(exist_ok=True)
    summary: dict[str, dict[str, float]] = {}
    for variant in VARIANTS:
        env = os.environ.copy()
        env["HW4_VARIANT"] = variant
        output = evaluation / f"{variant}.csv"
        completed = subprocess.run(
            [sys.executable, "hw4.py", "--data-folder", "public_test", "--output", str(output)],
            env=env, capture_output=True, text=True, check=False,
        )
        print(f"\n===== {variant} =====")
        print(completed.stdout)
        if completed.stderr:
            print(completed.stderr)
        if completed.returncode != 0:
            raise SystemExit(f"{variant} failed with exit code {completed.returncode}")
        summary[variant] = extract(completed.stdout)
    (evaluation / "ablation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\nSaved evaluation/ablation_summary.json")


if __name__ == "__main__":
    main()
