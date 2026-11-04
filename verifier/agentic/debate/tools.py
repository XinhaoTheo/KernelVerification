"""Debate-only tools and the registry that adds them to the Solo tools."""

from __future__ import annotations

from verifier.agentic.ledger import ClaimLedger, LedgerError
from verifier.agentic.state import ClaimStatus, Role, enum_value, utc_now_iso
from verifier.agentic.tools.registry import ToolContext, ToolRegistry, build_core_registry

from .description import (
    record_description_update,
    record_description_update_schema,
    request_description,
    request_description_schema,
)

_DEBATE_ROLES = {Role.DESCRIBER.value, Role.SKEPTIC.value, Role.EXPERIMENTER.value, Role.JUDGE.value}
_SHARED_TOOL_ROLES = {
    "inspect_kernel_source": _DEBATE_ROLES,
    "inspect_problem": _DEBATE_ROLES,
    "list_artifact_files": _DEBATE_ROLES,
    "read_artifact_file": _DEBATE_ROLES,
    "record_claim": {Role.SKEPTIC.value},
    "read_claim_ledger": _DEBATE_ROLES,
    "append_evidence": {Role.EXPERIMENTER.value},
    "update_claim_status": {Role.EXPERIMENTER.value},
    "run_python_probe": {Role.EXPERIMENTER.value},
    "run_claim_probe": {Role.EXPERIMENTER.value},
    "finalize_probe_evidence": {Role.EXPERIMENTER.value},
    "retrieve_experiment_history": {Role.SKEPTIC.value, Role.EXPERIMENTER.value, Role.JUDGE.value},
    "record_verdict": {Role.JUDGE.value},
}


def build_debate_registry() -> ToolRegistry:
    registry = build_core_registry()
    for name, roles in _SHARED_TOOL_ROLES.items():
        registry.allow_roles(name, roles)
    registry.register(
        name="request_description",
        description="Request a Describer clarification for source, contract, probe, or verdict ambiguity.",
        input_schema=request_description_schema(),
        allowed_roles={Role.SKEPTIC.value, Role.EXPERIMENTER.value, Role.JUDGE.value},
        handler=request_description,
        before="record_claim",
    )
    registry.register(
        name="record_description_update",
        description="Record a structured Describer update to the shared description model.",
        input_schema=record_description_update_schema(),
        allowed_roles={Role.DESCRIBER.value},
        handler=record_description_update,
        before="record_claim",
    )
    registry.register(
        name="record_no_new_claims",
        description="Record that the Skeptic reviewed the current evidence and found no new in-scope claims.",
        input_schema=record_no_new_claims_schema(),
        allowed_roles={Role.SKEPTIC.value},
        handler=record_no_new_claims,
        before="append_evidence",
    )
    registry.register(
        name="request_more_debate",
        description="Record that the Judge wants another debate round before final verdict.",
        input_schema=request_more_debate_schema(),
        allowed_roles={Role.JUDGE.value},
        handler=request_more_debate,
        before="record_verdict",
    )
    return registry


def request_more_debate_schema() -> dict:
    return {
        "type": "object",
        "required": ["reason"],
        "properties": {
            "reason": {"type": "string"},
            "focus_claims": {
                "type": "array", "items": {"type": "string"},
                "description": "Existing claim ids to revisit. Inconclusive claims are reopened for investigation; if omitted or empty, all inconclusive claims are reopened.",
            },
        },
        "additionalProperties": False,
    }


def request_more_debate(context: ToolContext, args: dict) -> dict:
    reason = str(args["reason"]).strip()
    if not reason:
        raise ValueError("reason must be non-empty")
    else:
        pass
    focus_claims = args.get("focus_claims", [])
    if not isinstance(focus_claims, list) or not all(isinstance(item, str) for item in focus_claims):
        raise ValueError("focus_claims must be a list of claim ids")
    else:
        pass

    ledger = ClaimLedger(context.state)
    # Validate all claims before mutation; reopening inconclusive claims makes them eligible for probes.
    focused = ([ledger.get_claim(claim_id) for claim_id in dict.fromkeys(focus_claims)]
               if focus_claims else context.state.claims)
    reopened = []
    for claim in focused:
        if enum_value(claim.status) == ClaimStatus.INCONCLUSIVE.value:
            ledger.update_claim_status(claim_id=claim.id, status=ClaimStatus.OPEN)
            reopened.append(claim.id)
        else:
            pass
    if reopened:
        context.state.skeptic_review = None
    else:
        pass

    context.state.convergence = {
        "request": "more_debate",
        "reason": reason,
        "focus_claims": focus_claims,
        "reopened_claims": reopened,
        "created_at": utc_now_iso(),
    }
    return context.state.convergence


def record_no_new_claims_schema() -> dict:
    return {
        "type": "object",
        "required": ["reason", "reviewed_claims"],
        "properties": {
            "reason": {"type": "string"},
            "reviewed_claims": {"type": "array", "items": {"type": "string"}},
        },
        "additionalProperties": False,
    }



def record_no_new_claims(context: ToolContext, args: dict) -> dict:
    if context.current_role != Role.SKEPTIC.value:
        raise LedgerError("record_no_new_claims can only be called by the skeptic")
    else:
        pass
    reviewed_claims = args.get("reviewed_claims") or []
    if not isinstance(reviewed_claims, list) or not all(isinstance(item, str) for item in reviewed_claims):
        raise LedgerError("reviewed_claims must be a list of claim ids")
    else:
        pass

    review = {
        "decision": "no_new_claims",
        "reason": str(args["reason"]),
        "reviewed_claims": reviewed_claims,
        "reviewed_tool_event_count": len(context.state.tool_events),
        "turn": context.current_turn,
        "tool_event_id": context.current_tool_event_id,
        "created_at": utc_now_iso(),
    }
    context.state.skeptic_review = review
    return review
