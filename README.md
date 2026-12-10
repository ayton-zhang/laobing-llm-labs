# Laobing LLM Course Labs

Hands-on practice and experiments for Teacher Laobing's (Thomas) LLM Engineering Course.

## Course 1: Prompt Engineering & Generation Config (`course_1/course_1.py`)

- **Dataset**: `knkarthick/dialogsum`
- **Model**: `Qwen/Qwen3.5-0.8B` (local GPU inference via `transformers`, replacing `FLAN-T5`)
- **Experiments**:
  1. **Without Prompt**: Baseline dialogue completion without instructions.
  2. **Chat Template & Thinking Mode**: Used `apply_chat_template(..., enable_thinking=False)` to prevent the 0.8B model from exhausting `max_new_tokens` inside `<think>` reasoning blocks.
  3. **Zero-shot Prompting**: Compared `Summary:` suffix, no suffix, FLAN-T5 style (`What's going on?`), and constrained rephrased prompts.
  4. **One-shot & Few-shot (1–5 shots)**: Observed entity leakage from earlier examples in 1–3 shots, best balance at 4-shot, factual drift at 5-shot, and sensitivity to dialogue-ending mistakes (`four` vs `six` oranges).
  5. **GenerationConfig**: Compared `Greedy (do_sample=False)` vs `do_sample=True` with `temperature=0.1`, `temperature=2.0`, and `top_k=5, top_p=0.9`.
