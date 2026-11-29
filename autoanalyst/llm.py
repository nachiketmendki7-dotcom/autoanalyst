"""Talk to the LLM through its API, and count tokens and cost.

Gemini, Groq, OpenAI and many others accept the same "OpenAI-compatible"
request format, so this one small client works for all of them. Which one
we call is decided only by config.yaml (base_url + model name).
"""
import os
import time

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

# Temporary problems worth waiting out and retrying.
RETRYABLE = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)


class LLMClient:
    def __init__(self, model_cfg, llm_cfg):
        self.model_cfg = model_cfg
        self.llm_cfg = llm_cfg
        key_name = model_cfg.get("api_key_env")
        api_key = os.environ.get(key_name, "") if key_name else "not-needed"
        if not api_key:
            raise RuntimeError(f"No API key: put {key_name}=your_key in the .env file.")
        self.client = OpenAI(base_url=model_cfg["base_url"], api_key=api_key,
                             timeout=120, max_retries=0)
        self.calls = []      # one record per call: tokens and cost
        self._last_call = 0.0

    def chat(self, messages, purpose=""):
        """Send messages to the LLM and return its reply as text."""
        # Wait a little between calls so we stay under the free-tier rate limit.
        wait = self._last_call + self.llm_cfg["min_seconds_between_calls"] - time.time()
        if wait > 0:
            time.sleep(wait)

        options = {"model": self.model_cfg["model"], "messages": messages,
                   "temperature": self.llm_cfg["temperature"],
                   "max_tokens": self.llm_cfg["max_output_tokens"]}
        if self.model_cfg.get("reasoning_effort"):
            options["reasoning_effort"] = self.model_cfg["reasoning_effort"]

        # If the API says "too many requests" (HTTP 429) or the connection drops,
        # wait 5 s, 10 s, 20 s, 40 s, 60 s and try again ("exponential backoff").
        retries = self.llm_cfg["max_rate_limit_retries"]
        for attempt in range(retries + 1):
            try:
                response = self.client.chat.completions.create(**options)
                break
            except RETRYABLE:
                if attempt == retries:
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))
        self._last_call = time.time()

        # Count tokens. "Thinking" tokens are billed as output; some APIs only
        # include them in total_tokens, so output = total - input when larger.
        u = response.usage
        tokens_in = u.prompt_tokens or 0
        tokens_out = max(u.completion_tokens or 0, (u.total_tokens or 0) - tokens_in)
        self.calls.append({"purpose": purpose, "input_tokens": tokens_in,
                           "output_tokens": tokens_out, "cost_usd": self.cost(tokens_in, tokens_out)})
        return response.choices[0].message.content or ""

    def cost(self, tokens_in, tokens_out):
        """Cost in US$ at the provider's list price (None if prices are unknown)."""
        p_in, p_out = self.model_cfg.get("price_input_per_1m"), self.model_cfg.get("price_output_per_1m")
        if p_in is None or p_out is None:
            return None
        return (tokens_in * p_in + tokens_out * p_out) / 1_000_000

    def usage(self):
        """Totals over all calls made by this client (one client = one run)."""
        costs = [c["cost_usd"] for c in self.calls]
        return {"llm_calls": len(self.calls),
                "input_tokens": sum(c["input_tokens"] for c in self.calls),
                "output_tokens": sum(c["output_tokens"] for c in self.calls),
                "cost_usd": None if None in costs else round(sum(costs), 6)}
