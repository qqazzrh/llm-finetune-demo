"""
prepare_data.py — Validate, analyze, and split training data for fine-tuning.

Usage:
    python src/prepare_data.py

Output:
    data/train.jsonl   — 80% split for training
    data/val.jsonl     — 20% split for validation
"""

import json
import os
import random
from pathlib import Path
from collections import Counter

try:
    import tiktoken
    enc = tiktoken.encoding_for_model("gpt-3.5-turbo")
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    print("Warning: tiktoken not installed. Install with: pip install tiktoken")


# ── Config ──────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_FILE = DATA_DIR / "raw.jsonl"
TRAIN_FILE = DATA_DIR / "train.jsonl"
VAL_FILE = DATA_DIR / "val.jsonl"

TRAIN_RATIO = 0.8
MAX_TOKENS_PER_EXAMPLE = 4096   # GPT-3.5-turbo context limit for fine-tuning
MIN_EXAMPLES = 10               # OpenAI minimum for fine-tuning
COST_PER_1K_TOKENS = 0.008     # GPT-3.5-turbo fine-tuning cost (check OpenAI pricing)

RANDOM_SEED = 42


# ── Helpers ──────────────────────────────────────────────────────────────────
def count_tokens(messages: list[dict]) -> int:
    """Count tokens in a list of messages (approximation of OpenAI's method)."""
    if not TIKTOKEN_AVAILABLE:
        # Rough character-based estimate: ~4 chars per token
        total_chars = sum(len(m.get("content", "")) for m in messages)
        return total_chars // 4

    num_tokens = 0
    for message in messages:
        num_tokens += 4  # per-message overhead
        for key, value in message.items():
            num_tokens += len(enc.encode(str(value)))
    num_tokens += 2  # reply primer
    return num_tokens


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file, returning a list of dicts."""
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  ERROR line {i}: {e}")
    return examples


def write_jsonl(examples: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


# ── Validation ───────────────────────────────────────────────────────────────
def validate_example(ex: dict, index: int) -> list[str]:
    """
    Validate a single example. Returns list of error strings (empty = valid).
    """
    errors = []

    if "messages" not in ex:
        errors.append(f"[{index}] Missing 'messages' key")
        return errors

    messages = ex["messages"]
    if not isinstance(messages, list):
        errors.append(f"[{index}] 'messages' must be a list")
        return errors

    roles = [m.get("role") for m in messages]
    if "system" not in roles:
        errors.append(f"[{index}] Missing system message")
    if "user" not in roles:
        errors.append(f"[{index}] Missing user message")
    if "assistant" not in roles:
        errors.append(f"[{index}] Missing assistant message")

    for j, m in enumerate(messages):
        if "role" not in m:
            errors.append(f"[{index}] Message {j} missing 'role'")
        if "content" not in m:
            errors.append(f"[{index}] Message {j} missing 'content'")
        if m.get("content", "").strip() == "":
            errors.append(f"[{index}] Message {j} has empty content")

    token_count = count_tokens(messages)
    if token_count > MAX_TOKENS_PER_EXAMPLE:
        errors.append(
            f"[{index}] Too many tokens: {token_count} > {MAX_TOKENS_PER_EXAMPLE}"
        )

    return errors


# ── Analysis ─────────────────────────────────────────────────────────────────
def analyze_examples(examples: list[dict]) -> dict:
    token_counts = [count_tokens(ex["messages"]) for ex in examples]
    question_lengths = [
        len(m["content"])
        for ex in examples
        for m in ex["messages"]
        if m["role"] == "user"
    ]
    answer_lengths = [
        len(m["content"])
        for ex in examples
        for m in ex["messages"]
        if m["role"] == "assistant"
    ]

    total_tokens = sum(token_counts)
    n_epochs = 3  # default for OpenAI fine-tuning
    estimated_cost = (total_tokens * n_epochs / 1000) * COST_PER_1K_TOKENS

    return {
        "n_examples": len(examples),
        "avg_tokens": sum(token_counts) / len(token_counts),
        "min_tokens": min(token_counts),
        "max_tokens": max(token_counts),
        "total_tokens": total_tokens,
        "avg_question_chars": sum(question_lengths) / len(question_lengths),
        "avg_answer_chars": sum(answer_lengths) / len(answer_lengths),
        "estimated_training_cost_usd": estimated_cost,
        "n_epochs_assumed": n_epochs,
    }


# ── Deduplication ─────────────────────────────────────────────────────────────
def deduplicate(examples: list[dict]) -> tuple[list[dict], int]:
    """Remove exact duplicate user questions."""
    seen_questions = set()
    unique = []
    removed = 0

    for ex in examples:
        question = next(
            (m["content"] for m in ex["messages"] if m["role"] == "user"), ""
        )
        q_key = question.strip().lower()
        if q_key not in seen_questions:
            seen_questions.add(q_key)
            unique.append(ex)
        else:
            removed += 1

    return unique, removed


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("HireSignal LLM Fine-Tuning — Data Preparation")
    print("=" * 60)

    # 1. Load
    if not RAW_FILE.exists():
        print(f"ERROR: {RAW_FILE} not found.")
        return

    print(f"\n[1] Loading {RAW_FILE}...")
    raw = load_jsonl(RAW_FILE)
    print(f"    Loaded {len(raw)} examples")

    # 2. Validate
    print("\n[2] Validating examples...")
    all_errors = []
    valid = []
    for i, ex in enumerate(raw):
        errors = validate_example(ex, i + 1)
        if errors:
            all_errors.extend(errors)
        else:
            valid.append(ex)

    if all_errors:
        print(f"    {len(all_errors)} validation error(s) found:")
        for err in all_errors[:10]:
            print(f"      {err}")
        if len(all_errors) > 10:
            print(f"      ... and {len(all_errors) - 10} more")
    else:
        print(f"    All {len(valid)} examples passed validation ✓")

    # 3. Deduplicate
    print("\n[3] Deduplicating...")
    unique, removed = deduplicate(valid)
    print(f"    Removed {removed} duplicates → {len(unique)} unique examples")

    if len(unique) < MIN_EXAMPLES:
        print(f"    WARNING: Only {len(unique)} examples — OpenAI requires {MIN_EXAMPLES} minimum.")

    # 4. Analyze
    print("\n[4] Dataset analysis...")
    stats = analyze_examples(unique)
    print(f"    Examples:           {stats['n_examples']}")
    print(f"    Avg tokens/example: {stats['avg_tokens']:.0f}")
    print(f"    Token range:        {stats['min_tokens']} – {stats['max_tokens']}")
    print(f"    Total tokens:       {stats['total_tokens']:,}")
    print(f"    Avg question chars: {stats['avg_question_chars']:.0f}")
    print(f"    Avg answer chars:   {stats['avg_answer_chars']:.0f}")
    print(f"\n    Estimated fine-tuning cost ({stats['n_epochs_assumed']} epochs):")
    print(f"      ${stats['estimated_training_cost_usd']:.2f} USD")
    print(f"    Note: Check current pricing at platform.openai.com/docs/guides/fine-tuning")

    # 5. Split
    print(f"\n[5] Splitting {TRAIN_RATIO*100:.0f}/{(1-TRAIN_RATIO)*100:.0f} train/val...")
    random.seed(RANDOM_SEED)
    shuffled = unique.copy()
    random.shuffle(shuffled)

    split_idx = int(len(shuffled) * TRAIN_RATIO)
    train = shuffled[:split_idx]
    val = shuffled[split_idx:]
    print(f"    Train: {len(train)} examples")
    print(f"    Val:   {len(val)} examples")

    # 6. Write
    print("\n[6] Writing output files...")
    write_jsonl(train, TRAIN_FILE)
    write_jsonl(val, VAL_FILE)
    print(f"    ✓ {TRAIN_FILE}")
    print(f"    ✓ {VAL_FILE}")

    print("\n" + "=" * 60)
    print("NEXT STEP: Open notebooks/01_data_prep.ipynb")
    print("=" * 60)


if __name__ == "__main__":
    main()
