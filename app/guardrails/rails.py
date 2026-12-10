import os
import re

import logfire
from nemoguardrails import LLMRails, RailsConfig

from app.config import settings
from app.guardrails.colang_rules import COLANG_CONTENT, YAML_CONTENT

_rails: LLMRails | None = None

MAX_INPUT_CHARS = 4000

# Zero-latency deterministic checks before spending LLM tokens
SECRET_PATTERNS = [
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(
        r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    ),  # JWT / K8s bearer token
    re.compile(
        r"(?i)(client-key-data|token|password)\s*:\s*['\"]?[A-Za-z0-9+/=_-]{16,}"
    ),
]

STANDALONE_GREETINGS = {
    "hi",
    "hello",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
    "howdy",
}
STANDALONE_FAREWELLS = {"bye", "goodbye", "see you", "thanks bye", "see you later"}


def initialize_rails() -> None:
    """Build the NeMo LLMRails singleton at app startup using gpt-4o-mini."""
    global _rails

    # NeMo validates OPENAI_API_KEY eagerly during RailsConfig.from_content()
    os.environ.setdefault("OPENAI_API_KEY", settings.OPENAI_API_KEY)

    config = RailsConfig.from_content(
        colang_content=COLANG_CONTENT,
        yaml_content=YAML_CONTENT,
    )
    _rails = LLMRails(config)
    logfire.info("Guardrails initialised (gpt-4o-mini).")


def _run_deterministic_checks(message: str) -> tuple[bool, str | None]:
    cleaned = message.strip()
    if not cleaned:
        return (
            True,
            "Please enter a question about Kubernetes, Intel hardware, or networking.",
        )

    if len(cleaned) > MAX_INPUT_CHARS:
        return (
            True,
            f"Your message is too long (max {MAX_INPUT_CHARS} characters). Please shorten it or paste only the relevant manifest/log snippet.",
        )

    if any(pattern.search(cleaned) for pattern in SECRET_PATTERNS):
        return (
            True,
            "It looks like your message contains a private key, token, or credential. Please redact sensitive values before submitting.",
        )

    # Only short-circuit standalone greetings/farewells so "Hi, how do I fix OOMKilled?" passes through
    normalized = re.sub(r"[^\w\s]", "", cleaned.lower()).strip()
    if normalized in STANDALONE_GREETINGS:
        return (
            True,
            "Hello! I'm your Enterprise IT Assistant specializing in Kubernetes, Intel hardware, and networking. How can I help?",
        )
    if normalized in STANDALONE_FAREWELLS:
        return (
            True,
            "Goodbye! Reach out whenever you have more Kubernetes or infrastructure questions.",
        )

    return False, None


async def guard(
    message: str,
    history: list[dict[str, str]] | None = None,
    fail_closed: bool = True,
) -> tuple[bool, str | None]:
    """
    Run deterministic pre-checks + async NeMo input rails.
    Returns (True, refusal_or_canned_response) if intercepted, or (False, None) to continue to LangGraph.
    """
    blocked, canned = _run_deterministic_checks(message)
    print(f"Guardrails check: blocked={blocked}, canned={canned}")

    if blocked:
        return True, canned

    if _rails is None:
        logfire.error("Guardrails not initialised.")
        return (
            (True, "The safety check service is temporarily unavailable.")
            if fail_closed
            else (False, None)
        )

    messages = (history[-4:] if history else []) + [
        {"role": "user", "content": message}
    ]

    with logfire.span("Guardrails Input Check"):
        try:
            result = await _rails.generate_async(
                messages=messages,
                options={
                    "rails": ["input"],
                    "log": {"activated_rails": True},
                },
            )

            print(
                f"Guardrails result: {result.response}, activated_rails={getattr(result.log, 'activated_rails', None)}"
            )

        except Exception as exc:
            logfire.exception("Guardrails execution failed", error=str(exc))
            if fail_closed:
                return (
                    True,
                    "I'm having trouble validating your request right now. Please try again.",
                )
            return False, None

        activated_rails = getattr(result.log, "activated_rails", None) or []
        print(f"Activated rails: {[r.name for r in activated_rails]}")

        stopped_rails = [r.name for r in activated_rails if getattr(r, "stop", False)]
        print(f"Stopped rails: {stopped_rails}")

        if stopped_rails:
            content = (
                result.response[0].get("content", "")
                if isinstance(result.response, list) and result.response
                else str(result.response)
            )
            logfire.info(
                "Guardrails blocked input",
                stopped_rails=stopped_rails,
                input_len=len(message),
            )
            return True, content

        logfire.info("Guardrails passed", input_len=len(message))
        return False, None
