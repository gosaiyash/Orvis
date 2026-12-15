"""Deterministic Rule Router for Jarvis.

Directs user queries to registered tools using exact patterns, regex triggers,
and deterministic intent extraction without invoking an LLM.
Measures latency and logs routing decisions.
"""

from __future__ import annotations

import re
import time
from typing import Any

from pydantic import BaseModel, Field

from jarvis.core.executor import ToolExecutor
from jarvis.core.gate import SafetyGate
from jarvis.core.logger import get_logger
from jarvis.core.registry import ToolRegistry, default_registry

logger = get_logger("jarvis.router")

# Words that mark a multi-part request rather than an application name.
_COMPOUND_WORDS = {"and", "then", "play", "search", "serach", "find", "with", "for", "to"}


class RouteDecision(BaseModel):
    """Result of a routing attempt."""

    matched: bool
    layer: str = "rule_router"
    tool_name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    latency_ms: float = 0.0
    llm_used: bool = False
    result: Any = None
    error: str | None = None


class RuleRouter:
    """Matches user input against deterministic rules and registered triggers."""

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        executor: ToolExecutor | None = None,
        gate: SafetyGate | None = None,
    ) -> None:
        """Args:
            registry: Tool registry to match against. Defaults to the global registry.
            executor: Gated executor that runs matched tools. Built from ``gate`` when omitted.
            gate: Safety gate for the default executor (a console-confirming SafetyGate when omitted).
        """
        self.registry = registry or default_registry
        self.executor = executor or ToolExecutor(registry=self.registry, gate=gate)

    def _normalize_text(self, text: str) -> str:
        """Strip excess whitespace and lowercase text for standard comparison."""
        cleaned = text.strip().lower()
        # Remove trailing question mark or period
        cleaned = re.sub(r"[?!.]+$", "", cleaned).strip()
        return cleaned

    def _match_calculator(self, raw_text: str, text: str) -> tuple[str, dict[str, Any]] | None:
        """Extract arithmetic expression from phrases like 'Calculate 25 * 14' or 'What is 25 multiplied by 14'."""
        # Convert verbal math operations to symbols
        normalized = text
        verbal_replacements = [
            (r"\bmultiplied\s+by\b", "*"),
            (r"\btimes\b", "*"),
            (r"\bdivided\s+by\b", "/"),
            (r"\bover\b", "/"),
            (r"\bplus\b", "+"),
            (r"\bminus\b", "-"),
            (r"\bto\s+the\s+power\s+of\b", "**"),
            (r"\bx\b", "*"),  # '25 x 14'
        ]
        for pattern, repl in verbal_replacements:
            normalized = re.sub(pattern, repl, normalized, flags=re.IGNORECASE)

        # Check for explicit prefixes: calculate, compute, what is
        calc_prefix_match = re.match(
            r"^(?:calculate|compute|what\s+is|what's|solve)\s+(.+)$",
            normalized,
            re.IGNORECASE,
        )
        if calc_prefix_match:
            candidate = calc_prefix_match.group(1).strip()
            # Verify candidate looks like math (digits and math operators)
            if re.search(r"\d", candidate) and re.match(r"^[\d\s\+\-\*\/\(\)\.\%\^]+$", candidate):
                return "calculator", {"expression": candidate}

        # Check for bare arithmetic expressions, e.g., '25 * 14' or '10 + 5'
        if re.match(r"^\s*[\d\.\(\)]+\s*[\+\-\*\/\%]\s*[\d\.\(\)]+", normalized):
            if re.match(r"^[\d\s\+\-\*\/\(\)\.\%\^]+$", normalized):
                return "calculator", {"expression": normalized}

        return None

    def _match_timer(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Extract timer duration from phrases like 'Set a timer for 10 seconds'."""
        pattern = re.compile(
            r"^(?:set\s+(?:a\s+)?timer|timer)\s+(?:for\s+)?(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)(?:\s+(?:for|named|called)\s+(.+))?$",
            re.IGNORECASE,
        )
        m = pattern.match(text)
        if m:
            val = float(m.group(1))
            unit = m.group(2).lower()
            label = m.group(3) or "Timer"

            # Convert to seconds
            if unit.startswith("sec"):
                seconds = int(val)
            elif unit.startswith("min"):
                seconds = int(val * 60)
            elif unit.startswith("hour") or unit.startswith("hr"):
                seconds = int(val * 3600)
            else:
                seconds = int(val)

            return "set_timer", {"seconds": seconds, "label": label.strip()}
        return None

    def _match_youtube(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """'play X', '... youtube ... play X', 'search youtube for X' -> play_youtube."""
        m = re.search(r"\bplay\s+(.+?)(?:\s+(?:on|in|from)\s+youtube)?$", text, re.IGNORECASE)
        if m and (text.lower().startswith("play ") or "youtube" in text.lower()):
            query = m.group(1).strip()
            if query:
                return "play_youtube", {"query": query}
        m = re.search(r"\b(?:search|serach|find|look\s+up)\s+(?:on\s+)?youtube\s+(?:for\s+)?(.+)$", text, re.IGNORECASE) \
            or re.search(r"\b(?:search|serach|find|look\s+up)\s+(?:for\s+)?(.+?)\s+on\s+youtube$", text, re.IGNORECASE)
        if m and m.group(1).strip():
            return "play_youtube", {"query": m.group(1).strip(), "autoplay": False}
        return None

    def _match_open_app(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Extract app name from phrases like 'Open Chrome' or 'Launch Notepad'."""
        pattern = re.compile(
            r"^(?:open|launch|start|run)\s+([a-zA-Z0-9_\-\. ]+)$",
            re.IGNORECASE,
        )
        m = pattern.match(text)
        if m:
            app_name = m.group(1).strip()
            # Exclude false positives like 'open url', 'open page', 'open website'
            if any(app_name.lower().startswith(prefix) for prefix in ("url", "page", "browser", "tab", "file", "website", "http", "site")):
                return None
            # An app name is a few words. Longer requests ("open chrome and search youtube for ...")
            # are left to the later tiers instead of being treated as one long app name.
            words = app_name.lower().split()
            if len(words) > 3 or any(w in _COMPOUND_WORDS for w in words):
                return None
            return "open_app", {"app_name": app_name}
        return None

    def _match_time_and_date(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Match time and date queries."""
        # Time patterns
        time_patterns = [
            r"^(?:what(?:'s|\s+is)?\s+(?:the\s+)?(?:current\s+)?time|what\s+time\s+is\s+it|current\s+time|tell\s+me\s+the\s+time)$"
        ]
        for p in time_patterns:
            if re.match(p, text, re.IGNORECASE):
                return "get_time", {}

        # Date patterns
        date_patterns = [
            r"^(?:what(?:'s|\s+is)?\s+(?:today'?s?|the)\s+date|what\s+date\s+is\s+it(?:\s+today)?|today'?s?\s+date|current\s+date|what\s+day\s+is\s+(?:it\s+)?today)$"
        ]
        for p in date_patterns:
            if re.match(p, text, re.IGNORECASE):
                return "get_date", {}

        return None

    def _match_weather(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Extract city name from phrases like 'Weather in India', 'What is the weather in London'."""
        pattern = re.compile(
            r"^(?:what(?:'s|\s+is)?\s+(?:the\s+)?weather\s+(?:in|for|at)|weather\s+(?:in|for|at)|forecast\s+(?:for|in))\s+(.+)$",
            re.IGNORECASE,
        )
        m = pattern.match(text)
        if m:
            city = m.group(1).strip()
            return "get_weather", {"city": city}
        if re.match(r"^weather$", text, re.IGNORECASE):
            return "get_weather", {"city": "London"}
        return None

    def _match_find_file(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Extract search pattern from phrases like 'find files *.py' or 'find files'."""
        pattern = re.compile(
            r"^(?:find|search)\s+files?(?:\s+(.+))?$",
            re.IGNORECASE,
        )
        m = pattern.match(text)
        if m:
            pat = m.group(1).strip() if m.group(1) else "*.*"
            return "find_file", {"pattern": pat}
        return None

    def _match_write_note(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Extract note text from phrases like 'write note buy milk' or 'write note: meeting'."""
        pattern = re.compile(
            r"^(?:write|save|take\s+(?:a\s+)?)\s*note\s*[:\-]?\s*(.*)$",
            re.IGNORECASE,
        )
        m = pattern.match(text)
        if m:
            content = m.group(1).strip()
            if content:
                words = content.split()
                title = "_".join(words[:3])
                return "write_note", {"title": title, "content": content}
            else:
                return "write_note", {"title": "quick_note", "content": "Empty note"}
        return None

    def _match_volume(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Extract volume level from phrases like 'set volume to 60' or 'volume 50'."""
        m = re.match(r"^(?:set\s+)?volume\s+(?:to\s+)?(\d+)\%?$", text, re.IGNORECASE)
        if m:
            return "set_volume", {"level": int(m.group(1))}
        if re.match(r"^mute(?:\s+audio)?$", text, re.IGNORECASE):
            return "set_volume", {"level": 0}
        return None

    def _match_memory(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Extract fact, query, or ID for memory operations."""
        m_rem = re.match(r"^remember(?:\s+that)?\s+(.+)$", text, re.IGNORECASE)
        if m_rem:
            return "remember_fact", {"fact": m_rem.group(1).strip()}

        m_rec = re.match(r"^recall(?:\s+about)?\s+(.+)$", text, re.IGNORECASE)
        if m_rec:
            return "recall", {"query": m_rec.group(1).strip()}

        m_for = re.match(r"^forget(?:\s+memory)?\s+#?(\d+)$", text, re.IGNORECASE)
        if m_for:
            return "forget", {"memory_id": int(m_for.group(1))}

        return None

    def _match_productivity(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Extract task or reminder details."""
        m_rem = re.match(r"^remind\s+me\s+to\s+(.+)$", text, re.IGNORECASE)
        if m_rem:
            return "create_reminder", {"message": m_rem.group(1).strip(), "due_time": "in 1 hour"}

        m_todo = re.match(r"^add\s+todo\s+(.+)$", text, re.IGNORECASE)
        if m_todo:
            return "add_todo", {"task": m_todo.group(1).strip()}

        return None

    def _match_web(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Extract web search query or destination URL."""
        # 1. URL pattern: 'open website https://...', 'open url https://...', 'go to https://...'
        url_match = re.search(r"(?:open\s+(?:website|url|webpage)?|go\s+to\s+(?:website|url|webpage)?)\s*(https?://[^\s]+)", text, re.IGNORECASE)
        if url_match:
            return "open_url", {"url": url_match.group(1).strip()}

        # 2. Bare URL: 'https://github.com'
        bare_url = re.match(r"^(https?://[^\s]+)$", text, re.IGNORECASE)
        if bare_url:
            return "open_url", {"url": bare_url.group(1).strip()}

        # 3. Web search: 'web search <query>', 'search online for <query>', 'search for <query>'
        search_match = re.search(r"^(?:web\s+search|search\s+(?:the\s+web|online|google)\s+for)\s+(.+)$", text, re.IGNORECASE)
        if search_match:
            return "web_search", {"query": search_match.group(1).strip()}

        # 4. GitHub shortcut: 'open github'
        if re.match(r"^open\s+github$", text, re.IGNORECASE):
            return "open_page", {"target": "home"}

        # 5. 'open youtube' opens the site (it is not an installed application)
        if re.match(r"^open\s+youtube[.!]?$", text.strip(), re.IGNORECASE):
            return "open_url", {"url": "https://www.youtube.com"}

        return None

    def _match_custom_triggers(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Scan registered tools for matching triggers only if the tool has no required arguments."""
        for tool_def in self.registry.list_tools():
            required = tool_def.parameters_schema.get("required", [])
            # Only trigger with empty args if the tool has no required arguments
            if not required:
                for trigger in tool_def.triggers:
                    if re.search(trigger, text, re.IGNORECASE):
                        return tool_def.name, {}
        return None

    def route_and_execute(self, query: str) -> RouteDecision:
        """Attempt to route and immediately execute the matched tool.

        Args:
            query: Raw user query string.

        Returns:
            RouteDecision detailing match status, tool, latency, and result.
        """
        start_time = time.perf_counter()
        normalized = self._normalize_text(query)

        # 1. Specialized Intent Matchers
        match = (
            self._match_time_and_date(normalized)
            or self._match_calculator(query, normalized)
            or self._match_timer(normalized)
            or self._match_youtube(normalized)
            or self._match_web(query)
            or self._match_open_app(normalized)
            or self._match_weather(normalized)
            or self._match_find_file(normalized)
            or self._match_write_note(normalized)
            or self._match_volume(normalized)
            or self._match_memory(normalized)
            or self._match_productivity(normalized)
            or self._match_custom_triggers(normalized)
        )

        if not match:
            latency = (time.perf_counter() - start_time) * 1000.0
            return RouteDecision(
                matched=False,
                layer="rule_router",
                confidence=0.0,
                latency_ms=round(latency, 2),
                llm_used=False,
            )

        tool_name, args = match
        tool_def = self.registry.get(tool_name)
        if not tool_def:
            latency = (time.perf_counter() - start_time) * 1000.0
            return RouteDecision(
                matched=False,
                layer="rule_router",
                tool_name=tool_name,
                error=f"Matched tool '{tool_name}' is not registered.",
                latency_ms=round(latency, 2),
                llm_used=False,
            )

        tool_res = self.executor.execute(tool_name, args, source="user_direct")
        latency = (time.perf_counter() - start_time) * 1000.0

        if tool_res.success:
            logger.info(
                f"[ROUTER] Layer=rule_router Tool={tool_name} "
                f"Latency={latency:.2f}ms LLM=False Result={tool_res.result}"
            )
        else:
            logger.error(f"[ROUTER] Tool '{tool_name}' did not run successfully: {tool_res.error}")

        return RouteDecision(
            matched=True,
            layer="rule_router",
            tool_name=tool_name,
            arguments=args,
            confidence=1.0,
            latency_ms=round(latency, 2),
            llm_used=False,
            result=tool_res.result if tool_res.success else None,
            error=None if tool_res.success else tool_res.error,
        )
