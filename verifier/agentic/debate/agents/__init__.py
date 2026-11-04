"""Role agents for the optional Debate method."""

from .describer import build_describer_agent
from .experimenter import build_experimenter_agent
from .judge import build_judge_agent
from .skeptic import build_skeptic_agent

__all__ = [
    "build_describer_agent",
    "build_experimenter_agent",
    "build_judge_agent",
    "build_skeptic_agent",
]
