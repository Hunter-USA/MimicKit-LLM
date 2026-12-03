"""
One interface over the Anthropic and OpenAI APIs, so generate.py runs the same prompt and retry loop
with either. A chat keeps its own conversation:

    client = providers.make_client(providers.provider_of(model))
    chat = providers.start_chat(client, model, system, effort, max_tokens)
    reply = chat.send(user_text)        # Reply: text, stop, stop_reason, usage

Credentials are the SDKs' standard ones: for Anthropic, ANTHROPIC_API_KEY if set, otherwise the
`ant auth login` profile; for OpenAI, OPENAI_API_KEY. Nothing here reads, prints or saves a credential.
"""

PROVIDER_ANTHROPIC = "anthropic"
PROVIDER_OPENAI = "openai"

CLIENT_MAX_RETRIES = 4
OPENAI_TIMEOUT = 900.0 # s, a long reasoning reply without streaming

STOP_END = "end"
STOP_TRUNCATED = "truncated"
STOP_REFUSAL = "refusal"

# USD per million tokens at the standard tier for short prompts (under 100K tokens for Claude,
# 272K for OpenAI). cache_write is the 5-minute (Claude) or 30-minute (OpenAI) write.
PRICES = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.20, "cache_write": 2.50},
    "gpt-6-luna": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
    "gpt-6.2-sol": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
}

# input_tokens counts only uncached input, as in the Anthropic API
USAGE_KEYS = ["input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"]


class TransientAPIError(Exception):
    """A rate limit, server error, connection error or failed response. The sample ends as api_error;
    other API errors (authentication, permission, bad request) are raised, since they affect every sample."""
    pass


class Reply:
    def __init__(self, text, stop, stop_reason, usage):
        self.text = text                # the visible text of the reply
        self.stop = stop                # STOP_END, STOP_TRUNCATED or STOP_REFUSAL
        self.stop_reason = stop_reason  # the API's own value, for the records
        self.usage = usage              # USAGE_KEYS, plus reasoning_tokens for OpenAI
        return


def provider_of(model):
    if (model.startswith("claude-")):
        return PROVIDER_ANTHROPIC
    if (model.startswith("gpt-")):
        return PROVIDER_OPENAI
    raise ValueError("unknown provider for model {!r}: expected a claude-* or gpt-* model".format(model))

def make_client(provider):
    if (provider == PROVIDER_ANTHROPIC):
        import anthropic
        return anthropic.Anthropic(max_retries=CLIENT_MAX_RETRIES)
    if (provider == PROVIDER_OPENAI):
        import openai
        return openai.OpenAI(max_retries=CLIENT_MAX_RETRIES, timeout=OPENAI_TIMEOUT)
    raise ValueError("unknown provider {!r}".format(provider))

def calc_cost(model, usage):
    price = PRICES.get(model)
    if (price is None):
        return None
    cost = (usage["input_tokens"] * price["input"]
            + usage["cache_creation_input_tokens"] * price["cache_write"]
            + usage["cache_read_input_tokens"] * price["cache_read"]
            + usage["output_tokens"] * price["output"]) / 1e6
    return cost

def start_chat(client, model, system, effort, max_tokens):
    provider = provider_of(model)
    if (provider == PROVIDER_ANTHROPIC):
        return AnthropicChat(client, model, system, effort, max_tokens)
    return OpenAIChat(client, model, system, effort, max_tokens)

def sdk_versions():
    versions = dict()
    for name in ["anthropic", "openai"]:
        try:
            versions[name] = __import__(name).__version__
        except ImportError:
            versions[name] = None
    return versions


#####################################################################
###===========================Anthropic===========================###
#####################################################################

class AnthropicChat:
    provider = PROVIDER_ANTHROPIC

    def __init__(self, client, model, system, effort, max_tokens):
        self._client = client
        self._model = model
        self._system = system
        self._effort = effort
        self._max_tokens = max_tokens
        self._messages = []
        return

    def send(self, user_text):
        import anthropic

        self._messages.append({"role": "user", "content": user_text})
        try:
            with self._client.messages.stream(model=self._model, max_tokens=self._max_tokens,
                                              system=self._system, messages=self._messages,
                                              thinking={"type": "adaptive"},
                                              output_config={"effort": self._effort}) as stream:
                response = stream.get_final_message()
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
            raise TransientAPIError(_error_text(e)) from e
        except anthropic.APIStatusError as e:
            if (e.status_code >= 500):
                raise TransientAPIError(_error_text(e)) from e
            raise

        # the blocks go back unchanged, thinking blocks included
        self._messages.append({"role": "assistant", "content": response.content})

        text = "".join(b.text for b in response.content if (b.type == "text"))
        if (response.stop_reason == "refusal"):
            stop = STOP_REFUSAL
        elif (response.stop_reason == "max_tokens"):
            stop = STOP_TRUNCATED
        else:
            stop = STOP_END
        usage = {key: int(getattr(response.usage, key, 0) or 0) for key in USAGE_KEYS}
        return Reply(text, stop, response.stop_reason, usage)

    def transcript(self):
        out = []
        for m in self._messages:
            content = m["content"]
            if (not isinstance(content, str)):
                content = [(b.to_dict() if hasattr(b, "to_dict") else b) for b in content]
            out.append({"role": m["role"], "content": content})
        return out


#####################################################################
###============================OpenAI=============================###
#####################################################################

class OpenAIChat:
    """
    Responses API without server-side storage (store=False). The reasoning goes back to the model as
    encrypted items, so a retry keeps the earlier reasoning without OpenAI keeping the conversation.
    """
    provider = PROVIDER_OPENAI

    def __init__(self, client, model, system, effort, max_tokens):
        self._client = client
        self._model = model
        self._system = system
        self._effort = effort
        self._max_tokens = max_tokens
        self._items = []
        return

    def send(self, user_text):
        import openai

        self._items.append({"role": "user", "content": user_text})
        try:
            response = self._client.responses.create(model=self._model, instructions=self._system,
                                                     input=self._items, reasoning={"effort": self._effort},
                                                     max_output_tokens=self._max_tokens, store=False,
                                                     include=["reasoning.encrypted_content"])
        except (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError) as e:
            raise TransientAPIError(_error_text(e)) from e
        except openai.APIStatusError as e:
            if (e.status_code >= 500):
                raise TransientAPIError(_error_text(e)) from e
            raise

        if (response.status == "failed"):
            raise TransientAPIError("response failed: {}".format(str(response.error)[:300]))

        self._items += list(response.output)

        reason = getattr(response.incomplete_details, "reason", None)
        stop_reason = response.status if (reason is None) else "{}:{}".format(response.status, reason)
        refusals = [c.refusal for item in response.output if (item.type == "message")
                    for c in item.content if (c.type == "refusal")]
        text = response.output_text or ""
        if (len(refusals) > 0 or reason == "content_filter"):
            stop = STOP_REFUSAL
            text = text or "\n".join(refusals)
        elif (reason == "max_output_tokens"):
            stop = STOP_TRUNCATED
        else:
            stop = STOP_END
        return Reply(text, stop, stop_reason, _openai_usage(response.usage))

    def transcript(self):
        out = []
        for item in self._items:
            d = item if isinstance(item, dict) else item.model_dump(exclude_none=True)
            d = dict(d)
            d.pop("encrypted_content", None) # opaque, and only useful to the API
            out.append(d)
        return out


def _openai_usage(usage):
    if (usage is None):
        return {key: 0 for key in USAGE_KEYS + ["reasoning_tokens"]}
    details = usage.input_tokens_details
    cached = int(getattr(details, "cached_tokens", 0) or 0)
    written = int(getattr(details, "cache_write_tokens", 0) or 0)
    reasoning = int(getattr(usage.output_tokens_details, "reasoning_tokens", 0) or 0)
    # OpenAI's input_tokens includes cached and cache-write tokens; here it is only the rest
    return {"input_tokens": max(0, int(usage.input_tokens) - cached - written),
            "output_tokens": int(usage.output_tokens), # includes reasoning, as Claude's includes thinking
            "cache_creation_input_tokens": written,
            "cache_read_input_tokens": cached,
            "reasoning_tokens": reasoning}

def _error_text(e):
    return "{}: {}".format(type(e).__name__, str(e)[:300])
