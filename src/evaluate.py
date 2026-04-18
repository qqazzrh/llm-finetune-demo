"""
evaluate.py — Scoring rubric and comparison utilities for fine-tuning evaluation.

Usage: imported by notebooks/02_baseline.ipynb and notebooks/04_evaluate.ipynb
"""

import json
import time
import os
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Test questions (held-out — NEVER add these to training data) ─────────────
TEST_QUESTIONS = [
    "Walk me through how you would launch an AI product with limited labeled data.",
    "How do you measure the ROI of a fine-tuning investment?",
    "Tell me about a time you had to kill a product or feature.",
    "How would you explain token limits and context windows to a non-technical VP?",
    "What's your framework for deciding when to retrain a model vs. updating prompts?",
    "How do you handle a situation where your AI model works well in testing but fails in production?",
    "Describe how you would build a feedback loop from user behavior into model improvement.",
    "What's the difference between overfitting and underfitting, and how do each affect a PM's roadmap decisions?",
    "How would you structure a sprint with an ML team that is used to research-style work?",
    "Tell me about a product decision you made that was unpopular but turned out to be right.",
    "What's your approach to setting quality benchmarks for generative AI features?",
    "How do you prioritize between investing in model accuracy vs. inference speed?",
    "Describe the data flywheel concept and how you would build one into a product.",
    "What would you do if your fine-tuned model showed signs of bias in production?",
    "How do you think about the 'last mile' problem in AI product adoption?",
]

SYSTEM_PROMPT = """You are an expert PM interview coach specializing in AI/LLM product roles. Give concise, structured answers in STAR format (Situation, Task, Action, Result). Include specific metrics, product frameworks, and clear business impact. Keep answers under 250 words."""

# ── Scoring rubric ────────────────────────────────────────────────────────────
SCORING_RUBRIC = """
Score the following PM interview answer on three dimensions. Return JSON only.

Dimensions:
1. structure (1-5): Does it follow STAR format clearly?
   5=perfect STAR with labeled sections, 4=clear STAR implied, 3=partial structure, 2=loose narrative, 1=no structure

2. specificity (1-5): Are there concrete metrics, numbers, or named frameworks?
   5=multiple specific metrics + named frameworks, 4=1-2 metrics or frameworks, 3=some specifics, 2=vague/generic, 1=no specifics at all

3. conciseness (1-5): Is the answer focused and under ~250 words?
   5=tight, focused, <200 words, 4=200-250 words, minimal fluff, 3=250-300 words, 2=300+ words or repetitive, 1=very long or off-topic

Return this exact JSON:
{
  "structure": <int 1-5>,
  "specificity": <int 1-5>,
  "conciseness": <int 1-5>,
  "rationale": "<one sentence explaining the scores>"
}
"""


@dataclass
class EvalResult:
    question: str
    approach: str           # "base", "prompt_engineered", "fine_tuned"
    model: str
    answer: str
    structure: float
    specificity: float
    conciseness: float
    avg_score: float
    latency_ms: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float


def score_answer(question: str, answer: str) -> dict:
    """Use GPT-4 as an LLM judge to score an answer on the rubric."""
    prompt = f"""Question: {question}

Answer to score:
{answer}

{SCORING_RUBRIC}"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"structure": 0, "specificity": 0, "conciseness": 0, "rationale": "parse error"}


def get_answer(
    question: str,
    model: str,
    approach: str,
    include_system_prompt: bool = True,
    max_tokens: int = 400,
) -> EvalResult:
    """
    Get a model answer and score it.

    Args:
        question: The interview question
        model: OpenAI model ID (e.g. "gpt-3.5-turbo" or fine-tuned model ID)
        approach: Label for this approach ("base", "prompt_engineered", "fine_tuned")
        include_system_prompt: Whether to include the coaching system prompt
        max_tokens: Max response tokens
    """
    messages = []
    if include_system_prompt:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": question})

    start = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.3,
        max_tokens=max_tokens,
    )
    latency_ms = int((time.time() - start) * 1000)

    answer = response.choices[0].message.content or ""
    usage = response.usage

    # Cost estimate (GPT-3.5-turbo rates — update for your actual model)
    input_cost_per_1k = 0.0010
    output_cost_per_1k = 0.0020
    cost = (usage.prompt_tokens / 1000 * input_cost_per_1k +
            usage.completion_tokens / 1000 * output_cost_per_1k)

    scores = score_answer(question, answer)

    avg = (scores.get("structure", 0) +
           scores.get("specificity", 0) +
           scores.get("conciseness", 0)) / 3

    return EvalResult(
        question=question,
        approach=approach,
        model=model,
        answer=answer,
        structure=scores.get("structure", 0),
        specificity=scores.get("specificity", 0),
        conciseness=scores.get("conciseness", 0),
        avg_score=round(avg, 2),
        latency_ms=latency_ms,
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        cost_usd=round(cost, 6),
    )


def run_evaluation(
    questions: list[str],
    model: str,
    approach: str,
    include_system_prompt: bool = True,
    delay_between_calls: float = 1.0,
) -> list[EvalResult]:
    """
    Run evaluation across all questions for one model/approach.
    Adds a small delay between calls to avoid rate limiting.
    """
    results = []
    for i, q in enumerate(questions):
        print(f"  [{i+1}/{len(questions)}] {q[:60]}...")
        result = get_answer(q, model, approach, include_system_prompt)
        results.append(result)
        if delay_between_calls > 0:
            time.sleep(delay_between_calls)
    return results


def summarize_results(results: list[EvalResult]) -> dict:
    """Compute aggregate metrics for a list of results."""
    if not results:
        return {}

    n = len(results)
    return {
        "approach": results[0].approach,
        "model": results[0].model,
        "n_questions": n,
        "avg_structure": round(sum(r.structure for r in results) / n, 2),
        "avg_specificity": round(sum(r.specificity for r in results) / n, 2),
        "avg_conciseness": round(sum(r.conciseness for r in results) / n, 2),
        "avg_overall": round(sum(r.avg_score for r in results) / n, 2),
        "avg_latency_ms": round(sum(r.latency_ms for r in results) / n),
        "avg_tokens_per_call": round(sum(r.total_tokens for r in results) / n),
        "total_cost_usd": round(sum(r.cost_usd for r in results), 4),
        "cost_per_call_usd": round(sum(r.cost_usd for r in results) / n, 6),
    }


def save_results(results: list[EvalResult], filename: str) -> Path:
    """Save results to the results/ directory."""
    path = RESULTS_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2, ensure_ascii=False)
    print(f"Results saved to {path}")
    return path


def load_results(filename: str) -> list[EvalResult]:
    """Load results from the results/ directory."""
    path = RESULTS_DIR / filename
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [EvalResult(**d) for d in data]


def print_comparison_table(summaries: list[dict]) -> None:
    """Print a formatted comparison table."""
    print("\n" + "=" * 80)
    print(f"{'Approach':<20} {'Structure':>10} {'Specific':>10} {'Concise':>10} {'Overall':>10} {'Latency':>10} {'Cost/call':>12}")
    print("-" * 80)
    for s in summaries:
        print(
            f"{s['approach']:<20} "
            f"{s['avg_structure']:>10.2f} "
            f"{s['avg_specificity']:>10.2f} "
            f"{s['avg_conciseness']:>10.2f} "
            f"{s['avg_overall']:>10.2f} "
            f"{s['avg_latency_ms']:>9}ms "
            f"${s['cost_per_call_usd']:>11.6f}"
        )
    print("=" * 80 + "\n")
