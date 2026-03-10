"""Download HLE (Humanity's Last Exam) dataset from HuggingFace.

Usage:
    # Set HF_TOKEN in .env or environment, then:
    python -m experiments.hle.download

    # Or pass token directly:
    python -m experiments.hle.download --token hf_YOUR_TOKEN

Downloads the 2,500 test questions to:
    experiments/hle/data/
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

DATASET_ID = "cais/hle"
OUTPUT_DIR = Path(__file__).resolve().parent / "data"


def download(token: str | None = None, text_only: bool = False):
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

    print("Logging in to HuggingFace...")
    login(token=hf_token)

    print("Downloading HLE test set...")
    ds = load_dataset(DATASET_ID, split="test")
    print(f"Got {len(ds)} questions")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tasks = []
    skipped_image = 0
    for example in ds:
        has_image = bool(example.get("image"))

        # Optionally skip image questions (SOAR is text-only for now)
        if text_only and has_image:
            skipped_image += 1
            continue

        task = {
            "task_id": example["id"],
            "question": example["question"],
            "answer": example.get("answer", ""),
            "answer_type": example.get("answer_type", "exactMatch"),
            "category": example.get("category", ""),
            "raw_subject": example.get("raw_subject", ""),
            "has_image": has_image,
        }
        tasks.append(task)

    # Save tasks JSON
    suffix = "_text" if text_only else ""
    tasks_file = OUTPUT_DIR / f"hle_test{suffix}.json"
    with open(tasks_file, "w") as f:
        json.dump(tasks, f, indent=2)

    # Print summary
    cat_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}
    for t in tasks:
        cat = t["category"] or "unknown"
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        at = t["answer_type"]
        type_counts[at] = type_counts.get(at, 0) + 1

    print(f"\nSaved {len(tasks)} tasks to {tasks_file}")
    if skipped_image:
        print(f"Skipped {skipped_image} image questions (--text-only)")

    print("\nAnswer type distribution:")
    for at, count in sorted(type_counts.items()):
        print(f"  {at}: {count}")

    print("\nCategory distribution:")
    for cat in sorted(cat_counts):
        print(f"  {cat}: {cat_counts[cat]}")

    # Save examples
    examples_file = OUTPUT_DIR / "examples.txt"
    with open(examples_file, "w") as f:
        for at in ["exactMatch", "multipleChoice"]:
            f.write(f"\n{'='*60}\n{at} EXAMPLES\n{'='*60}\n\n")
            at_tasks = [t for t in tasks if t["answer_type"] == at]
            for t in at_tasks[:5]:
                f.write(f"[{t['category']}] {t['raw_subject']}\n")
                f.write(f"Q: {t['question'][:300]}\n")
                f.write(f"A: {t['answer']}\n\n")

    print(f"Examples saved to {examples_file}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download HLE benchmark")
    parser.add_argument("--token", help="HuggingFace token (or set HF_TOKEN in .env)")
    parser.add_argument("--text-only", action="store_true",
                        help="Skip questions with images (SOAR is text-only)")
    args = parser.parse_args()
    download(args.token, text_only=args.text_only)
