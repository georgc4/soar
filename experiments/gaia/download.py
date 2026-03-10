"""Download GAIA benchmark validation set from HuggingFace.

Usage:
    # Set HF_TOKEN in .env or environment, then:
    python -m experiments.gaia.download

    # Or pass token directly:
    python -m experiments.gaia.download --token hf_YOUR_TOKEN

Downloads the 165 validation questions (with public answers) to:
    experiments/gaia/data/
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Load .env if available
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
except ImportError:
    pass

DATASET_ID = "gaia-benchmark/GAIA"
OUTPUT_DIR = Path(__file__).resolve().parent / "data"


def download(token: str | None = None):
    try:
        from datasets import load_dataset
        from huggingface_hub import login
    except ImportError:
        print("ERROR: Install dependencies first:")
        print("  uv pip install datasets huggingface_hub")
        sys.exit(1)

    # Resolve token
    hf_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not hf_token:
        print("ERROR: No HuggingFace token found.")
        print("Set HF_TOKEN in .env or pass --token")
        sys.exit(1)

    print(f"Logging in to HuggingFace...")
    login(token=hf_token)

    print(f"Downloading GAIA validation set...")
    # GAIA has configs: 2023_all, 2023_level1, 2023_level2, 2023_level3
    ds = load_dataset(DATASET_ID, "2023_all", split="validation", trust_remote_code=True)

    print(f"Got {len(ds)} questions")

    # Save to JSON for easy use
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tasks = []
    for i, example in enumerate(ds):
        task = {
            "task_id": example.get("task_id", f"gaia_{i}"),
            "question": example["Question"],
            "level": example.get("Level", 0),
            "answer": example.get("Final answer", ""),
            "file_name": example.get("file_name", ""),
            "annotator_metadata": example.get("Annotator Metadata", {}),
        }
        tasks.append(task)

        # Download associated files if any
        file_name = example.get("file_name", "")
        if file_name and example.get("file_path"):
            files_dir = OUTPUT_DIR / "files"
            files_dir.mkdir(exist_ok=True)
            # The dataset includes file content as bytes
            # We'll handle this in the harness when needed

    # Save tasks JSON
    tasks_file = OUTPUT_DIR / "gaia_validation.json"
    with open(tasks_file, "w") as f:
        json.dump(tasks, f, indent=2)

    # Print summary
    level_counts = {}
    for t in tasks:
        lvl = t["level"]
        level_counts[lvl] = level_counts.get(lvl, 0) + 1

    print(f"\nSaved {len(tasks)} tasks to {tasks_file}")
    print("Level distribution:")
    for lvl in sorted(level_counts):
        print(f"  Level {lvl}: {level_counts[lvl]} questions")

    # Save a few examples for quick reference
    examples_file = OUTPUT_DIR / "examples.txt"
    with open(examples_file, "w") as f:
        for lvl in [1, 2, 3]:
            f.write(f"\n{'='*60}\nLEVEL {lvl} EXAMPLES\n{'='*60}\n\n")
            lvl_tasks = [t for t in tasks if t["level"] == lvl]
            for t in lvl_tasks[:3]:
                f.write(f"Q: {t['question'][:200]}\n")
                f.write(f"A: {t['answer']}\n")
                if t["file_name"]:
                    f.write(f"File: {t['file_name']}\n")
                f.write("\n")

    print(f"Examples saved to {examples_file}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download GAIA benchmark")
    parser.add_argument("--token", help="HuggingFace token (or set HF_TOKEN in .env)")
    args = parser.parse_args()
    download(args.token)
