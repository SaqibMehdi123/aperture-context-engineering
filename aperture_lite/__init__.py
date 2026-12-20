"""aperture_lite -- context engineering for AI agents (Aperture distillation).

Token savings with accuracy kept: guardrailed truncation, a searchable
archive, in-span elision, and automatic evidence re-admission, in one
stdlib-only package. Multilingual (CJK-aware) and endpoint-safe (tool-call
pairing preserved).

    from aperture_lite import Curator

    ap = Curator(token_budget=8192)
    chat = ap.session()
    chat.system("You are a careful support agent.")
    chat.constraints(["Refunds need manager approval."])
    reply = chat.turn("Where is my order 1234?", your_model_fn)

One-shot (no loop changes) - note the tuple unpack:

    from aperture_lite import curate_messages

    curated, report = curate_messages(messages, token_budget=4000)
    response = client.chat.completions.create(model=..., messages=curated)
"""

from aperture_lite.adapters import MessageCurator, curate_messages
from aperture_lite.archive import (
    ArchivedSpan,
    EmbeddingRetriever,
    Match,
    Retriever,
    SpanArchive,
    SQLiteArchive,
    has_cjk,
    tokenize,
)
from aperture_lite.engine import (
    SPAN_ASSISTANT,
    SPAN_CONSTRAINT,
    SPAN_CONVERSATION,
    SPAN_FACT,
    SPAN_SUMMARY,
    SPAN_SYSTEM,
    SPAN_TOOL_RESULT,
    ChatSession,
    Curator,
    CuratedContext,
    DroppedSpan,
    Guardrail,
    HeuristicSelector,
    IMAGE_TOKENS,
    ProtectedClasses,
    Span,
    StepReport,
    Window,
    WindowDiff,
    calibrate_token_counter,
    estimate_tokens,
    looks_like_constraint,
    missing_evidence,
    op_dedupe,
    op_elide,
    op_keep_recent,
    reset_token_counter,
    salient_tokens,
    set_token_counter,
    specific_references,
)
from aperture_lite.emit import (
    has_orphan_tool_message,
    spans_to_messages,
    split_system,
    validate_messages,
)
from aperture_lite.integrations import (
    aperture_middleware,
    claude_agent_archive,
    langgraph_pre_model_hook,
    openai_agents_filter,
    wrap_anthropic,
    wrap_openai,
)
from aperture_lite.tools import ARCHIVE_SEARCH_TOOL, anthropic_tool_schema, bind_tools
from aperture_lite.trace import ProbeSpec, SurvivalProbes, TraceLedger

__version__ = "0.13.1"

__all__ = [
    "__version__",
    "Curator",
    "ChatSession",
    "CuratedContext",
    "StepReport",
    "Span",
    "Window",
    "WindowDiff",
    "DroppedSpan",
    "ProtectedClasses",
    "Guardrail",
    "HeuristicSelector",
    "SpanArchive",
    "EmbeddingRetriever",
    "Match",
    "Retriever",
    "SQLiteArchive",
    "ArchivedSpan",
    "TraceLedger",
    "SurvivalProbes",
    "ProbeSpec",
    "curate_messages",
    "MessageCurator",
    "split_system",
    "calibrate_token_counter",
    "spans_to_messages",
    "has_orphan_tool_message",
    "validate_messages",
    "estimate_tokens",
    "set_token_counter",
    "reset_token_counter",
    "IMAGE_TOKENS",
    "looks_like_constraint",
    "salient_tokens",
    "missing_evidence",
    "specific_references",
    "tokenize",
    "has_cjk",
    "op_keep_recent",
    "op_dedupe",
    "op_elide",
    "bind_tools",
    "anthropic_tool_schema",
    "ARCHIVE_SEARCH_TOOL",
    "wrap_openai",
    "wrap_anthropic",
    "langgraph_pre_model_hook",
    "openai_agents_filter",
    "claude_agent_archive",
    "aperture_middleware",
    # span classes
    "SPAN_SYSTEM",
    "SPAN_CONSTRAINT",
    "SPAN_FACT",
    "SPAN_TOOL_RESULT",
    "SPAN_CONVERSATION",
    "SPAN_ASSISTANT",
    "SPAN_SUMMARY",
]
