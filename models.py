from __future__ import annotations

from typing import Any, Dict, List, Literal, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

GRID_SIZE = 10
AGENT_IDS = (
    "medical_agent",
    "police_agent",
    "logistics_agent",
    "communication_agent",
    "commander_agent",
)
AGENT_ALIASES = {
    "medical": "medical_agent",
    "police": "police_agent",
    "logistics": "logistics_agent",
    "communication": "communication_agent",
    "commander": "commander_agent",
}
ACTION_TYPES = ("dispatch", "block", "route", "allocate", "broadcast")


class ActionModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: str
    action_type: Literal["dispatch", "block", "route", "allocate", "broadcast"]
    target: Tuple[int, int]
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("agent_id")
    @classmethod
    def validate_agent_id(cls, value: str) -> str:
        normalized = AGENT_ALIASES.get(value, value)
        if normalized not in AGENT_IDS:
            raise ValueError(f"agent_id must be one of {AGENT_IDS} or aliases {tuple(AGENT_ALIASES)}")
        return normalized

    @field_validator("target")
    @classmethod
    def validate_target(cls, value: Tuple[int, int]) -> Tuple[int, int]:
        if len(value) != 2:
            raise ValueError("target must be [x, y]")
        x, y = value
        if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE):
            raise ValueError("target out of bounds for 10x10 grid")
        return value


class ObservationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    visible_events: List[Dict[str, Any]]
    resource_status: Dict[str, Any]
    agent_status: Dict[str, Any]
    messages: List[Dict[str, Any]]
    decision_context: Dict[str, Any]
    time_step: int


class StepResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observations: Dict[str, ObservationModel]
    reward: float
    done: bool
    info: Dict[str, Any]


class ResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: Literal[1, 2, 3] = 1
    seed: int = 42


class StepLogModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int
    observation: Dict[str, Any]
    action: Dict[str, Any]
    reward: float
    outcome: Dict[str, Any]
