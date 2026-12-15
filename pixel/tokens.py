"""Token arithmetic. Image cost is exact. Text cost is an estimate unless the API counts it."""
import math

PATCH = 28
TIERS = {  # name: (max long edge px, max visual tokens)
    "standard": (1568, 1568),
    "hires": (2576, 4784),  # Claude 4.7 and later
}
DEFAULT_CHARS_PER_TOKEN = 3.3


def image_tokens(width: int, height: int) -> int:
    return math.ceil(width / PATCH) * math.ceil(height / PATCH)


def fits(width: int, height: int, tier: str) -> bool:
    edge, cap = TIERS[tier]
    return max(width, height) <= edge and image_tokens(width, height) <= cap


def estimate_text_tokens(text: str, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    return math.ceil(len(text) / chars_per_token)


def count_text_tokens(text: str, model: str) -> int:
    """Exact count through the Anthropic API. Needs the `anthropic` package and credentials."""
    from anthropic import Anthropic

    return Anthropic().messages.count_tokens(model=model, messages=[{"role": "user", "content": text}]).input_tokens
