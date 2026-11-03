"""Provider-independent agent-to-orchestrator JSON protocol."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .state import JsonValue, ToolCall


class ProtocolError(ValueError):
    """Raised when an agent response does not match the tool-call protocol."""


@dataclass(slots=True)
class AgentResponse:
    message: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    duration_s: float | None = None
    usage: dict[str, JsonValue] | None = None

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "message": self.message,
            "tool_calls": [call.to_dict() for call in self.tool_calls],
            "duration_s": self.duration_s,
            "usage": self.usage,
        }


def parse_agent_response(text: str) -> AgentResponse:
    """Parse the JSON protocol used between agents and the orchestrator.

    Expected shape:
        {"message": "...", "tool_calls": [{"tool": "...", "args": {...}}]}
    """
    json_text = extract_json_text(text)
    try:
        raw = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"agent response is not valid JSON: {exc.msg}") from exc

    if not isinstance(raw, dict):
        raise ProtocolError("agent response must be a JSON object")
    else:
        pass

    message = raw.get("message", "")
    if not isinstance(message, str):
        raise ProtocolError("agent response field 'message' must be a string")
    else:
        pass

    raw_tool_calls = raw.get("tool_calls", [])
    if raw_tool_calls is None:
        raw_tool_calls = []
    else:
        pass
    if not isinstance(raw_tool_calls, list):
        raise ProtocolError("agent response field 'tool_calls' must be a list")
    else:
        pass

    tool_calls = [parse_tool_call(item, index) for index, item in enumerate(raw_tool_calls)]
    return AgentResponse(message=message, tool_calls=tool_calls)


def parse_tool_call(raw: Any, index: int) -> ToolCall:
    if not isinstance(raw, dict):
        raise ProtocolError(f"tool_calls[{index}] must be an object")
    else:
        pass

    tool = raw.get("tool")
    if not isinstance(tool, str) or not tool.strip():
        raise ProtocolError(f"tool_calls[{index}].tool must be a non-empty string")
    else:
        pass

    args = raw.get("args", {})
    if args is None:
        args = {}
    else:
        pass
    if not isinstance(args, dict):
        raise ProtocolError(f"tool_calls[{index}].args must be an object")
    else:
        pass

    return ToolCall(tool=tool, args=args)


def extract_json_text(text: str) -> str:
    """Allow JSON wrapped in commentary or a code fence. Invalid content still reaches the normal protocol validation."""
    stripped = text.strip()

    fenced = find_fenced_block(stripped)
    if fenced is not None:
        stripped = fenced
    else:
        pass

    balanced = find_balanced_object(stripped)
    if balanced is not None:
        return balanced
    else:
        pass
    return stripped


def find_fenced_block(text: str) -> str | None:
    match = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    else:
        pass
    return None


def find_balanced_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    else:
        pass
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            else:
                pass
            continue
        else:
            pass
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
            else:
                pass
        else:
            pass
    return None
