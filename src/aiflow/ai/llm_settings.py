"""Which LLM the assistant talks to, and how it authenticates.

Credentials and endpoints for both engines the assistant can drive: an
OpenAI-compatible chat endpoint (keyring or ``OPENAI_API_KEY``, endpoint from
``~/.pyiron_aiflow_config.json``) and the ``claude`` CLI (keyring or
``ANTHROPIC_API_KEY``).  Everything is resolved per call, so a credential saved
from the GUI settings panel takes effect without a kernel restart.

A few thin single-turn helpers (:func:`_openai_generate`,
:func:`_ollama_generate`, :func:`extract_code`) are kept for notebooks that
call a model directly.
"""

from __future__ import annotations

import json
import pathlib
import re
import warnings
from typing import Any, List, Optional

import keyring

_CONFIG_PATH = pathlib.Path.home() / ".pyiron_aiflow_config.json"

MODEL = "openai-gpt-oss-120b"  # "gpt-oss:120b" for Ollama

#: Endpoint used when neither the config file nor the environment names one.
DEFAULT_API_BASE = "https://chat-ai.academiccloud.de/v1"


def get_api_key() -> Optional[str]:
    """The OpenAI-compatible API key: keyring, then ``OPENAI_API_KEY``.

    Resolved on *every* call rather than once at import, so a key stored from
    the GUI settings panel takes effect without a kernel restart.
    """
    try:
        value = keyring.get_password("openai", "api_key")
    except Exception as exc:  # no usable credential store on this machine
        warnings.warn(f"Could not read the API key from the keyring: {exc}")
        value = None
    if value and value.strip():
        return value

    import os

    value = os.environ.get("OPENAI_API_KEY")
    return value if value and value.strip() else None


def get_api_base() -> str:
    """The OpenAI-compatible endpoint URL.

    Order: the ``AI_CREDENTIALS.openai_base_url`` entry of
    ``~/.pyiron_aiflow_config.json`` (what the GUI settings panel writes), then
    ``OPENAI_API_BASE``, then :data:`DEFAULT_API_BASE`.  Read fresh each call
    for the same reason as :func:`get_api_key`.
    """
    try:
        if _CONFIG_PATH.is_file():
            with open(_CONFIG_PATH) as f:
                section = json.load(f).get("AI_CREDENTIALS") or {}
            url = section.get("openai_base_url")
            if isinstance(url, str) and url.strip():
                return url.strip()
    except Exception as exc:
        warnings.warn(f"Failed to read AI_CREDENTIALS from the config: {exc}")

    import os

    url = os.environ.get("OPENAI_API_BASE")
    if url and url.strip():
        return url.strip()
    return DEFAULT_API_BASE


def get_anthropic_api_key() -> Optional[str]:
    """The Anthropic key for the ``claude`` CLI: keyring, then the environment.

    The CLI reads ``ANTHROPIC_API_KEY`` from its environment, so a key stored in
    the keyring only reaches it if a caller puts it there — see the ``env`` dict
    assembled in :mod:`aiflow.ai.workflow_assistant`.
    """
    try:
        value = keyring.get_password("anthropic", "api_key")
    except Exception as exc:
        warnings.warn(f"Could not read the Anthropic key from the keyring: {exc}")
        value = None
    if value and value.strip():
        return value

    import os

    value = os.environ.get("ANTHROPIC_API_KEY")
    return value if value and value.strip() else None


def __getattr__(name: str):
    """Keep ``from aiflow.ai.llm_settings import API_KEY`` working.

    ``API_KEY`` used to be a module constant.  It is now resolved per access so
    that importers see a key stored after this module was first imported.
    """
    if name == "API_KEY":
        return get_api_key()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _list_available_models(
    *,
    api_key: str | None = None,
    api_base: str | None = None,
) -> list[str]:
    """
    Return a list of model identifiers that the provider exposes.

    The function uses the ``/models`` endpoint (the same call the official
    OpenAI Python client uses).  It works for any OpenAI‑compatible service.

    ``api_key`` / ``api_base`` default to whatever :func:`get_api_key` and
    :func:`get_api_base` resolve *at call time* — the defaults must not be
    frozen at import, or a credential entered in the GUI would need a kernel
    restart to be picked up.
    """
    try:
        import openai
    except ImportError as exc:  # pragma: no cover
        raise ImportError("install `openai>=1.0`") from exc

    if api_key is None:
        api_key = get_api_key()
    if api_base is None:
        api_base = get_api_base()

    client_kwargs = {}
    if api_key is not None:
        client_kwargs["api_key"] = api_key
    if api_base is not None:
        client_kwargs["base_url"] = api_base.rstrip("/")

    client = openai.OpenAI(**client_kwargs)

    # The SDK returns a ``ModelList`` object; we only need the ``id`` field.
    try:
        model_list = client.models.list()
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"Failed to fetch model list: {exc}") from exc

    return [m.id for m in model_list.data]


def _openai_generate(
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    stream: bool = False,
    temperature: float = 0.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    debug: bool = False,
) -> tuple[str, Optional[str]]:
    """
    Generate text using an OpenAI‑compatible provider (OpenAI ≥ 1.0 SDK).

    The function is tolerant to a few different response schemas:
      * ``choices[0].message.content``          – normal chat response
      * ``choices[0].message.reasoning``       – provider‑specific field
      * ``choices[0].message.reasoning_content`` – provider‑specific field
      * ``choices[0].text``                    – classic completion endpoint

    Parameters
    ----------
    model, prompt, max_tokens, stream, temperature – same as before.
    api_key   – optional API key; ``None`` resolves via :func:`get_api_key`
                (keyring, then ``OPENAI_API_KEY``).
    api_base  – base URL of the provider; ``None`` resolves via
                :func:`get_api_base` (config, then ``OPENAI_API_BASE``, then
                :data:`DEFAULT_API_BASE`).
    debug     – if ``True`` prints the raw JSON payload for each request/stream.

    Returns
    -------
    tuple[str, Optional[str]]
        (content, reasoning) where reasoning is None if not available.
        Raises ``RuntimeError`` if no text cannot be located.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Import the new SDK (lazy import for a nicer error message)
    # ------------------------------------------------------------------
    try:
        import openai  # version >= 1.0
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "The `openai` package (>= 1.0) is required. Install it with "
            "`pip install openai`."
        ) from exc

    # ------------------------------------------------------------------
    # 2️⃣  Build the client (thread‑safe, no global mutation)
    # ------------------------------------------------------------------
    if api_key is None:
        api_key = get_api_key()
    if api_base is None:
        api_base = get_api_base()

    client_kwargs: dict[str, Any] = {}
    if api_key is not None:
        client_kwargs["api_key"] = api_key
    if api_base is not None:
        client_kwargs["base_url"] = api_base.rstrip("/")  # no trailing slash

    client = openai.OpenAI(**client_kwargs)

    # ------------------------------------------------------------------
    # 3️⃣  Payload – we use the chat endpoint (single‑turn)
    # ------------------------------------------------------------------
    messages = [{"role": "user", "content": prompt}]

    # ------------------------------------------------------------------
    # 4️⃣  Helper to pull both content and reasoning from a response object
    # ------------------------------------------------------------------
    def _extract_content_and_reasoning(
        choice: Any,
    ) -> tuple[Optional[str], Optional[str]]:
        """
        Extract both content and reasoning from a choice object.
        Returns (content, reasoning) tuple.
        """
        content = None
        reasoning = None

        # Extract chat-style: message.content
        try:
            content = choice.message.content
        except Exception:
            pass

        # Extract provider-specific: reasoning / reasoning_content
        try:
            # ``choice.message`` may be a pydantic model or a dict‑like object.
            msg = choice.message
            # attribute access first
            reasoning = getattr(msg, "reasoning", None) or getattr(
                msg, "reasoning_content", None
            )
            if reasoning is None and isinstance(msg, dict):
                # fallback to dict-style access
                for key in ("reasoning", "reasoning_content"):
                    if msg.get(key):
                        reasoning = msg.get(key)
                        break
        except Exception:
            pass

        # Fallback to classic completion endpoint: text
        if content is None and reasoning is None:
            try:
                content = choice.text
            except Exception:
                pass

        return content, reasoning

    # ------------------------------------------------------------------
    # 5️⃣  Streaming path
    # ------------------------------------------------------------------
    if stream:
        generated_parts: List[str] = []

        try:
            chunk_iter = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
            )
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"OpenAI request failed: {exc}") from exc

        for chunk in chunk_iter:
            if debug:
                print(
                    "🔹 streaming chunk →",
                    json.dumps(chunk.model_dump(), ensure_ascii=False),
                )

            # Each chunk is a ``ChatCompletionChunk`` with ``choices`` list.
            try:
                delta = chunk.choices[0].delta
                # ``delta`` may contain only a ``role`` field on the first chunk.
                # The actual text (or reasoning) lives in ``delta.content`` or
                # ``delta.reasoning``.
                # We reuse the same extraction helper on the delta object.
                part, _ = _extract_content_and_reasoning(delta)
                if part:
                    generated_parts.append(part)
            except Exception as exc:  # pragma: no cover
                raise RuntimeError(
                    f"Unexpected streaming chunk format: {json.dumps(chunk.model_dump(), ensure_ascii=False)}"
                ) from exc

        return "".join(generated_parts), None

    # ------------------------------------------------------------------
    # 6️⃣  Non‑streaming path
    # ------------------------------------------------------------------
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=False,
        )
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"OpenAI request failed: {exc}") from exc

    if debug:
        print("🔹 full response →", json.dumps(resp.model_dump(), ensure_ascii=False))

    # The response contains a ``choices`` list – we look at the first one.
    try:
        first_choice = resp.choices[0]
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Response does not contain a `choices` array.") from exc

    content, reasoning = _extract_content_and_reasoning(first_choice)
    if content is not None:
        return content, reasoning

    # ------------------------------------------------------------------
    # 7️⃣  If we get here we really don't know where the text lives.
    # ------------------------------------------------------------------
    raise RuntimeError(
        "Could not locate generated text in the provider's response. "
        "Enable `debug=True` to see the raw payload and adjust the extractor."
    )


def _ollama_generate(
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    stream: bool = True,
    temperature: float = 0,
) -> str:
    """
    Call the local Ollama server and return the generated text.

    Parameters
    ----------
    model : str
        Model name, e.g. ``"gpt-oss:120b"``.
    prompt : str
        Prompt to send to the model.
    max_tokens : int
        Maximum number of tokens to generate.
    stream : bool, optional
        If ``True`` (default) the endpoint returns a stream of JSON lines.
        If ``False`` a single JSON object is returned.

    Returns
    -------
    str
        The concatenated generated text.
    """
    import json

    import requests

    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }

    resp = requests.post(
        "http://localhost:11434/api/generate",
        json=payload,
        timeout=120,  # avoid hanging notebooks
        stream=stream,  # let ``requests`` keep the connection open if streaming
    )
    resp.raise_for_status()

    if stream:
        # Ollama streams a sequence of JSON objects, one per line.
        # We collect the ``response`` field from each chunk.
        generated_parts = []
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue  # skip empty keep‑alive lines
            try:
                chunk = json.loads(line)
                generated_parts.append(chunk.get("response", ""))
            except json.JSONDecodeError:
                # If a line cannot be parsed, raise a clear error.
                raise RuntimeError(f"Failed to decode Ollama stream line: {line!r}")
        return "".join(generated_parts)
    else:
        # Non‑streaming mode – a single JSON document.
        data = resp.json()
        return data.get("response", "")


def extract_code(text):
    """Extract Python code from triple backticks, or return full text if no blocks."""
    match = re.search(r"```python(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    match2 = re.search(r"```(.*?)```", text, re.DOTALL)  # without python hint
    if match2:
        return match2.group(1).strip()
    return text.strip()
