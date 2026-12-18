"""Token and cost accounting per domain.

Prices are USD per 1M tokens and are estimates: providers change them, so
override with PRICE_INPUT_PER_M / PRICE_OUTPUT_PER_M in .env when needed.
"""

from __future__ import annotations

PRICES_PER_M: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    # Groq-hosted open models
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "llama-3.1-8b-instant": (0.05, 0.08),
    # Together
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": (0.88, 0.88),
}


def price_for(model: str, price_in: float | None = None, price_out: float | None = None) -> tuple[float, float]:
    if price_in is not None and price_out is not None:
        return price_in, price_out  # explicit override from settings
    if model in PRICES_PER_M:
        return PRICES_PER_M[model]
    for name, p in PRICES_PER_M.items():  # tolerate dated suffixes, e.g. gpt-4o-mini-2024-07-18
        if model.startswith(name):
            return p
    return (0.0, 0.0)  # local / unknown model


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int,
                  price_in: float | None = None, price_out: float | None = None) -> float:
    p_in, p_out = price_for(model, price_in, price_out)
    return round(prompt_tokens / 1e6 * p_in + completion_tokens / 1e6 * p_out, 6)