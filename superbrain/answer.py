"""One call for Hermes: documents + tools + badge + footer.

answer(client, question, docs_conn=..., model_id=...) does:
  1. look up your documents (fiber_docs) and add the top sources to the prompt
  2. run the model with the selected toolkit (tool_loop.run_with_tools)
  3. check citations against the sources that were provided
  4. decide one badge and build the footer line with the path marker

Badge rules (strictest wins):
  check_this  - a tool result disagrees with FINAL, or the answer cites a source
                that wasn't provided
  verified    - a tool ran and FINAL matches it
  cited       - no tool needed, the answer cites provided sources and quotes no
                spec numbers without a citation
  unverified  - everything else

Toolkit selection:
  use_tools=True with tools=None -> fiber_toolkit (default, backward compatible)
  use_tools=True with tools=... and call_tool_fn=... -> any toolkit (e.g. general_toolkit)
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from superbrain import fiber_docs, tool_loop
from superbrain.fiber_toolkit import TOOL_SCHEMAS as FIBER_TOOL_SCHEMAS
from superbrain.fiber_toolkit import call_tool as FIBER_CALL_TOOL

BADGE_ICON = {"verified": "🟢 Verified", "cited": "📄 Cited", "check_this": "🔴 Check this",
              "unverified": "⚪ Unverified"}


@dataclass
class Answer:
    text: str
    final: str | None
    badge: str
    footer: str
    sources: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    citations: dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0


def combine_badge(tool_badge: str, citations: dict[str, Any]) -> str:
    if tool_badge == "check_this" or citations.get("invalid_citations"):
        return "check_this"
    if tool_badge == "verified":
        return "verified"
    if citations.get("cited") and not citations.get("uncited_numbers"):
        return "cited"
    return "unverified"


def answer(client: tool_loop.ChatClient, question: str, *,
           docs_conn: sqlite3.Connection | None = None, k_docs: int = 3,
           model_id: str = "unknown", temperature: float = 0.0,
           use_tools: bool = True,
           tools: list[dict[str, Any]] | None = None,
           call_tool_fn: Callable[[str, dict], dict] = FIBER_CALL_TOOL) -> Answer:
    start = time.perf_counter()
    chunks = fiber_docs.search(docs_conn, question, k_docs) if docs_conn is not None else []
    context = fiber_docs.build_context(chunks)
    base = tool_loop.SYSTEM_PROMPT if use_tools else tool_loop.PLAIN_PROMPT
    system_prompt = base + ("\n\n" + context if context else "")

    # Default tools to fiber toolkit for backward compatibility
    if use_tools and tools is None:
        tools = FIBER_TOOL_SCHEMAS

    if use_tools:
        result = tool_loop.run_with_tools(client, question, temperature=temperature,
                                          system_prompt=system_prompt,
                                          tools=tools,
                                          call_tool_fn=call_tool_fn)
    else:
        result = tool_loop.run_plain(client, question, temperature=temperature,
                                     system_prompt=system_prompt)

    cites = fiber_docs.check_citations(result.answer, chunks)
    badge = combine_badge(result.badge, cites)
    by_label = {c.label: c for c in chunks}
    sources = [f"{by_label[l].source}" + (f" ({by_label[l].section})" if by_label[l].section else "")
               for l in cites["cited"]]
    latency = time.perf_counter() - start

    footer = " · ".join(filter(None, [
        BADGE_ICON[badge],
        f"sources: {', '.join(sources)}" if sources else "",
        f"tools: {len([c for c in result.tool_calls if c['result'].get('ok')])}" if use_tools else "",
        f"engine=reasoning path=single_pass model={model_id} temp={temperature:g}",
        f"{latency:.1f} s",
    ]))
    return Answer(result.answer, result.final, badge, footer, sources,
                  result.tool_calls, cites, latency)
