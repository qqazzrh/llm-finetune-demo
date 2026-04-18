# LLM Fine-Tuning Demo — AI PM Interview Coach

> A project demonstrating the full fine-tuning lifecycle: data curation → baseline evaluation → fine-tuning → comparison analysis.

---

## Problem Statement

Generic LLMs give unfocused, overly broad answers to PM interview questions. They lack the structured, metrics-driven, framework-consistent style that top PM interviews demand.

**Hypothesis:** A fine-tuned model trained on high-quality STAR-format PM interview answers will outperform prompt engineering on structural consistency and answer quality — without increasing inference cost.

---

## Why Fine-Tuning (Not RAG, Not Prompt Engineering)?

| Approach | Good For | Why Not Here |
|---|---|---|
| Prompt Engineering | Steering behavior, style | Inconsistent across turns; adds tokens every call |
| RAG | Grounding in external facts | The problem is *style/format*, not missing knowledge |
| Fine-Tuning | Teaching a consistent output style | ✅ This is the right tool |

Fine-tuning encodes the desired output *style and structure* into model weights — you get consistency without paying for a long system prompt on every call.

---

## Approach

1. **Data**: 40 hand-curated PM interview Q&A pairs (STAR format, AI/ML PM focus)
2. **Model**: `gpt-3.5-turbo` fine-tuning via OpenAI API
3. **Evaluation**: 15 held-out test questions scored on 3 dimensions (structure, specificity, conciseness)
4. **Comparison**: Base model vs. prompt-engineered vs. fine-tuned

---

## Results

Evaluated on 15 held-out questions, scored by GPT-4o-mini judge on 3 dimensions (1–5 scale).

| Approach | Structure (1–5) | Specificity (1–5) | Conciseness (1–5) | Avg Score | Cost/call |
|---|---|---|---|---|---|
| Base GPT-3.5 | 2.80 | 2.27 | 3.87 | 2.98 | $0.000568 |
| Prompt Engineering | **4.53** | **3.73** | **4.00** | **4.09** | $0.000509 |
| Fine-tuned | 3.20 | 2.93 | 4.00 | 3.38 | $0.000688 |

**Key finding:** Prompt engineering outperformed fine-tuning on this dataset — a realistic and instructive result.

---

## Key Learnings

- **Prompt engineering won this round**: PE scored 4.09 avg vs. 3.38 for fine-tuned. With only 40 training examples, the model didn't fully internalize the STAR style — it improved over base (+13%) but couldn't match a well-crafted system prompt.
- **Fine-tuning still adds value over base**: Structure jumped from 2.80 → 3.20 and specificity from 2.27 → 2.93, confirming the model learned *something* from the training data.
- **The honest conclusion**: Fine-tuning needs more data (100–200+ examples) or a harder task where prompt engineering hits a ceiling. The right call here would be to validate demand with PE first, then invest in fine-tuning once volume justifies it — exactly the hybrid approach described in the training data.

---

## Run It Yourself

```bash
# 1. Install dependencies
pip install openai jupyter pandas tiktoken python-dotenv

# 2. Add your API key
cp .env.example .env
# edit .env and add your key

# 3. Run notebooks in order
jupyter notebook
# → notebooks/01_data_prep.ipynb
# → notebooks/02_baseline.ipynb
# → notebooks/03_finetune.ipynb   (wait ~15–30 min for job)
# → notebooks/04_evaluate.ipynb
```

**Estimated cost**: ~$1–3 total (training + inference for evaluation)

---

## When Would You NOT Fine-Tune?

- **Data < 20–30 examples**: Use few-shot prompting instead
- **Rapidly changing requirements**: Fine-tuning bakes in behavior; hard to update
- **One-off task**: Training cost doesn't amortize
- **Domain knowledge gaps**: Fine-tuning teaches style, not facts — use RAG for knowledge

---

## Files

```
llm/
├── data/
│   ├── raw.jsonl          # Source Q&A pairs (40 examples)
│   ├── train.jsonl        # Training split (auto-generated)
│   └── val.jsonl          # Validation split (auto-generated)
├── notebooks/
│   ├── 01_data_prep.ipynb     # Data curation, validation, cost estimate
│   ├── 02_baseline.ipynb      # Baseline + prompt engineering evaluation
│   ├── 03_finetune.ipynb      # Fine-tuning job submission + monitoring
│   └── 04_evaluate.ipynb      # Comparison analysis + results table
├── src/
│   ├── prepare_data.py    # Data validation and splitting logic
│   └── evaluate.py        # Scoring rubric + comparison logic
└── results/               # JSON output from evaluation runs
```
