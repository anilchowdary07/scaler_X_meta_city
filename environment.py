from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from models import ACTION_TYPES, AGENT_IDS, ActionModel, ObservationModel, StepLogModel


@dataclass
class RewardWeights:
    survival: float = 1.0
    time_penalty: float = 1.0
    coordination: float = 1.0
    resource_efficiency: float = 1.0
    misinformation: float = 1.0
    repeated_action: float = 1.0
    ignored_tasks: float = 1.0
    long_term_stability: float = 1.0
    infrastructure_recovery: float = 1.0
    coordination_efficiency: float = 1.0
    trust_recovery: float = 1.0
    triage_conflict: float = 1.0
    strategic_tradeoff: float = 1.0


class CrisisWorldEnv:
    SCENARIO_PROFILES = {
        "earthquake": {
            "panic_growth_rate": 2.5,
            "aftershock_probability": 0.1,
            "road_block_probability": 0.2,
            "hospital_overload_rate": 1.8,
        },
        "flood": {
            "panic_growth_rate": 1.8,
            "water_spread_rate": 0.3,
            "mobility_penalty": 0.5,
        },
        "blackout": {
            "panic_growth_rate": 2.0,
            "communication_failure_rate": 0.25,
            "trust_decay_rate": 1.5,
        },
    }

    ROLE_ACTIONS = {
        "medical_agent": {"dispatch", "route", "allocate", "broadcast"},
        "police_agent": {"dispatch", "route", "block", "broadcast"},
        "logistics_agent": {"dispatch", "route", "allocate", "broadcast"},
        "communication_agent": {"broadcast", "route"},
        "commander_agent": set(ACTION_TYPES),
    }

    def __init__(
        self,
        grid_size: int = 10,
        max_steps: int = 100,
        panic_threshold: float = 100.0,
        seed: int = 42,
        reward_weights: Optional[RewardWeights] = None,
    ) -> None:
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.panic_threshold = panic_threshold
        self.rng = random.Random(seed)
        self.reward_weights = reward_weights or RewardWeights()
        self.level = 1
        self.reset(level=1, seed=seed)

    # OpenEnv-style API
    def reset(
        self, level: int = 1, seed: Optional[int] = None, scenario: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        if level not in (1, 2, 3):
            raise ValueError("level must be 1, 2, or 3")
        if seed is not None:
            self.rng.seed(seed)
        self.level = level
        self.step_count = 0
        self.total_reward = 0.0
        self.dead_count = 0
        self.saved_count = 0
        self.panic_level = 5.0 * level
        self.trust_score = 80.0
        self.no_progress_steps = 0
        self.trajectory: List[Dict[str, Any]] = []
        self.scenario = scenario or {1: "earthquake", 2: "flood", 3: "blackout"}[level]
        if self.scenario not in self.SCENARIO_PROFILES:
            raise ValueError("scenario must be one of earthquake, flood, blackout")
        self.scenario_profile = copy.deepcopy(self.SCENARIO_PROFILES[self.scenario])
        self.message_ttl = 6
        self.active_effects: List[Dict[str, Any]] = []
        self.event_log: List[Dict[str, Any]] = []
        self.system_state = {
            "infrastructure_health": 100.0,
            "communication_integrity": 100.0,
            "mobility_index": 1.0,
        }
        self.fuel_level = 100.0
        self.district_panic: Dict[Tuple[int, int], float] = {}
        self.response_time_samples: List[float] = []
        self.coordination_hits = 0
        self.message_count = 0
        self.misinformation_impact = 0.0
        self.available_ambulances = 1 + level
        self.ambulance_cooldowns: List[int] = []
        self.simultaneous_resolution_buffer: List[Dict[str, Any]] = []
        self.prev_step_snapshot = {
            "panic_level": self.panic_level,
            "trust_score": self.trust_score,
            "infrastructure_health": self.system_state["infrastructure_health"],
            "deaths": self.dead_count,
        }

        self.hospitals = [
            {"id": "h1", "pos": (1, 1), "capacity": 4 + level, "occupancy": 0},
            {"id": "h2", "pos": (8, 2), "capacity": 3 + level, "occupancy": 0},
        ]
        self.shelters = [
            {"id": "s1", "pos": (2, 8), "capacity": 6 + level, "occupancy": 0},
            {"id": "s2", "pos": (7, 7), "capacity": 6 + level, "occupancy": 0},
        ]

        self.blocked_roads = set()
        if level >= 2:
            self.blocked_roads.update({(4, 4), (4, 5), (5, 5)})
        if level == 3:
            self.blocked_roads.update({(3, 6), (6, 3), (6, 6), (2, 5), (5, 2)})

        casualty_count = {1: 1, 2: 3, 3: 6}[level]
        self.casualties = []
        for idx in range(casualty_count):
            pos = (self.rng.randint(0, 9), self.rng.randint(0, 9))
            while pos in self.blocked_roads:
                pos = (self.rng.randint(0, 9), self.rng.randint(0, 9))
            self.casualties.append(
                {
                    "id": f"c{idx}",
                    "pos": pos,
                    "severity": self.rng.randint(1, 3),
                    "status": "waiting",
                    "time_waiting": 0,
                }
            )

        self.events = [
            {"type": self.scenario, "location": (5, 5), "intensity": level + 1},
            {"type": "casualties", "count": casualty_count},
        ]

        self.agents = {
            aid: {
                "id": aid,
                "pos": self._spawn_point(aid),
                "last_action_key": None,
                "repeated_count": 0,
                "assigned_task": None,
            }
            for aid in AGENT_IDS
        }
        self.messages: List[Dict[str, Any]] = []
        self.message_counter = 0
        return self._all_observations()

    def state(self) -> Dict[str, Any]:
        return copy.deepcopy(
            {
                "level": self.level,
                "grid_size": self.grid_size,
                "step_count": self.step_count,
                "max_steps": self.max_steps,
                "hospitals": self.hospitals,
                "shelters": self.shelters,
                "blocked_roads": list(self.blocked_roads),
                "casualties": self.casualties,
                "events": self.events,
                "agents": self.agents,
                "messages": self.messages,
                "scenario": self.scenario,
                "active_effects": self.active_effects,
                "system_state": copy.deepcopy(self.system_state),
                "metrics": self.metrics(),
            }
        )

    def step(self, action: Dict[str, Any] | ActionModel) -> Dict[str, Any]:
        self.prev_step_snapshot = {
            "panic_level": self.panic_level,
            "trust_score": self.trust_score,
            "infrastructure_health": self.system_state["infrastructure_health"],
            "deaths": self.dead_count,
        }
        action_model = self._validate_action(action)
        actor = self.agents[action_model.agent_id]
        action_key = (
            action_model.action_type,
            action_model.target,
            json.dumps(action_model.metadata, sort_keys=True),
        )

        repeated_action = action_key == actor["last_action_key"]
        if repeated_action:
            actor["repeated_count"] += 1
        else:
            actor["repeated_count"] = 0
        actor["last_action_key"] = action_key

        outcome = self._apply_action(action_model)
        generated_events = self.generate_dynamic_events()
        time_effects = self.apply_global_time_effects()
        outcome["panic_delta"] += time_effects["panic_delta"]
        outcome["trust_delta"] += time_effects["trust_delta"]
        outcome["deaths"] += time_effects["deaths"]
        outcome["system_effects"] = time_effects["effects"]
        outcome["generated_events"] = generated_events
        dynamics = self._advance_world_dynamics()
        outcome["deaths"] += dynamics["deaths"]
        outcome["lives_saved"] += dynamics["lives_saved"]

        ignored_tasks = self._ignored_task_penalty(outcome["progress"])
        components = self._reward_components(
            lives_saved=outcome["lives_saved"],
            deaths=outcome["deaths"],
            cooperation=outcome["cooperation"],
            balanced_allocation=outcome["balanced_allocation"],
            overloaded=outcome["overloaded"],
            misinformation=outcome["misinformation"],
            repeated_action=repeated_action,
            ignored_tasks=ignored_tasks,
            cooperation_confidence=float(outcome.get("cooperation_confidence", 0.0)),
            prev_snapshot=self.prev_step_snapshot,
            triage_conflict=bool(outcome.get("triage_conflict", False)),
            strategic_tradeoff=bool(outcome.get("strategic_tradeoff", False)),
        )
        reward = self._weighted_reward(components)

        self.step_count += 1
        self.total_reward += reward
        self.saved_count += outcome["lives_saved"]
        self.dead_count += outcome["deaths"]
        self.panic_level = max(0.0, self.panic_level + outcome["panic_delta"])
        self.trust_score = min(100.0, max(0.0, self.trust_score + outcome["trust_delta"]))
        self.system_state["communication_integrity"] = min(
            100.0, max(0.0, self.system_state["communication_integrity"])
        )
        self.system_state["infrastructure_health"] = min(
            100.0, max(0.0, self.system_state["infrastructure_health"])
        )
        self.system_state["mobility_index"] = min(1.0, max(0.1, self.system_state["mobility_index"]))

        done = (
            self._all_casualties_handled()
            or self.step_count >= self.max_steps
            or self.panic_level >= self.panic_threshold
        )
        observations = self._all_observations()
        coordination_details = outcome.get("coordination_details")
        info = {
            "reward_components": components,
            "outcome": outcome,
            "metrics": self.metrics(),
            "reason": self._explain_action(action_model, outcome),
            "coordination": bool(coordination_details),
            "used_message": coordination_details["message_id"] if coordination_details else None,
            "sender_agent_id": coordination_details["sender_agent_id"] if coordination_details else None,
            "receiver_agent_id": coordination_details["receiver_agent_id"] if coordination_details else None,
            "message_id": coordination_details["message_id"] if coordination_details else None,
            "reward_breakdown": {
                "survival": components["survival_reward"],
                "time": components["time_penalty"],
                "coordination": components["coordination_reward"],
                "resource": components["resource_efficiency"],
                "misinfo": components["misinformation_penalty"],
            },
            "cause_effect": "; ".join(outcome.get("system_effects", [])) if outcome.get("system_effects") else "Local action impact only.",
            "reward_change_reason": self._reward_change_reason(components),
            "dominant_system_factor": self._dominant_system_factor(components),
            "validation_feedback": {"valid": True, "violations": []},
        }

        self.trajectory.append(
            StepLogModel(
                step=self.step_count,
                observation=observations,
                action=action_model.model_dump(),
                reward=reward,
                outcome=info,
            ).model_dump()
        )

        return {
            "observations": observations,
            "reward": reward,
            "done": done,
            "info": info,
        }

    def step_multi(self, actions: Dict[str, Dict[str, Any] | ActionModel]) -> Dict[str, Any]:
        if not actions:
            raise ValueError("actions must include at least one agent action")
        self.prev_step_snapshot = {
            "panic_level": self.panic_level,
            "trust_score": self.trust_score,
            "infrastructure_health": self.system_state["infrastructure_health"],
            "deaths": self.dead_count,
        }

        action_models: Dict[str, ActionModel] = {}
        repeated_flags: Dict[str, bool] = {}
        per_agent_outcomes: Dict[str, Dict[str, Any]] = {}
        for agent_id in sorted(actions):
            action_model = self._validate_action(actions[agent_id])
            if action_model.agent_id != agent_id:
                raise ValueError(f"action key {agent_id} must match action.agent_id {action_model.agent_id}")
            action_models[agent_id] = action_model
            actor = self.agents[agent_id]
            action_key = (
                action_model.action_type,
                action_model.target,
                json.dumps(action_model.metadata, sort_keys=True),
            )
            repeated_flags[agent_id] = action_key == actor["last_action_key"]
            actor["last_action_key"] = action_key
            actor["repeated_count"] = actor["repeated_count"] + 1 if repeated_flags[agent_id] else 0

        for agent_id in sorted(action_models):
            outcome = self._apply_action(action_models[agent_id], detect_cooperation=False)
            per_agent_outcomes[agent_id] = outcome

        for agent_id in sorted(action_models):
            if action_models[agent_id].action_type == "broadcast":
                continue
            coordination_details = self._is_cooperation(action_models[agent_id])
            per_agent_outcomes[agent_id]["cooperation"] = bool(coordination_details)
            per_agent_outcomes[agent_id]["coordination_details"] = coordination_details
            if coordination_details:
                self.coordination_hits += 1
                per_agent_outcomes[agent_id]["cooperation_confidence"] = float(
                    coordination_details["effective_weight"]
                )

        generated_events = self.generate_dynamic_events()
        time_effects = self.apply_global_time_effects()
        aggregate = {
            "lives_saved": 0,
            "deaths": time_effects["deaths"],
            "cooperation": False,
            "balanced_allocation": False,
            "overloaded": False,
            "misinformation": False,
            "panic_delta": time_effects["panic_delta"],
            "trust_delta": time_effects["trust_delta"],
            "progress": False,
            "coordination_details": None,
            "cooperation_confidence": 0.0,
            "triage_conflict": False,
            "strategic_tradeoff": False,
            "system_effects": time_effects["effects"],
            "generated_events": generated_events,
        }
        for outcome in per_agent_outcomes.values():
            aggregate["lives_saved"] += outcome["lives_saved"]
            aggregate["deaths"] += outcome["deaths"]
            aggregate["panic_delta"] += outcome["panic_delta"]
            aggregate["trust_delta"] += outcome["trust_delta"]
            aggregate["cooperation"] = aggregate["cooperation"] or outcome["cooperation"]
            aggregate["balanced_allocation"] = aggregate["balanced_allocation"] or outcome["balanced_allocation"]
            aggregate["overloaded"] = aggregate["overloaded"] or outcome["overloaded"]
            aggregate["misinformation"] = aggregate["misinformation"] or outcome["misinformation"]
            aggregate["progress"] = aggregate["progress"] or outcome["progress"]
            aggregate["triage_conflict"] = aggregate["triage_conflict"] or outcome.get("triage_conflict", False)
            aggregate["strategic_tradeoff"] = aggregate["strategic_tradeoff"] or outcome.get(
                "strategic_tradeoff", False
            )
            if outcome.get("coordination_details") and aggregate["coordination_details"] is None:
                aggregate["coordination_details"] = outcome["coordination_details"]
            aggregate["cooperation_confidence"] = max(
                aggregate["cooperation_confidence"],
                float(outcome.get("cooperation_confidence", 0.0)),
            )

        dynamics = self._advance_world_dynamics()
        aggregate["deaths"] += dynamics["deaths"]
        aggregate["lives_saved"] += dynamics["lives_saved"]

        ignored_tasks = self._ignored_task_penalty(aggregate["progress"])
        repeated_any = any(repeated_flags.values())
        components = self._reward_components(
            lives_saved=aggregate["lives_saved"],
            deaths=aggregate["deaths"],
            cooperation=aggregate["cooperation"],
            balanced_allocation=aggregate["balanced_allocation"],
            overloaded=aggregate["overloaded"],
            misinformation=aggregate["misinformation"],
            repeated_action=repeated_any,
            ignored_tasks=ignored_tasks,
            cooperation_confidence=float(aggregate.get("cooperation_confidence", 0.0)),
            prev_snapshot=self.prev_step_snapshot,
            triage_conflict=aggregate["triage_conflict"],
            strategic_tradeoff=aggregate["strategic_tradeoff"],
        )
        reward = self._weighted_reward(components)

        self.step_count += 1
        self.total_reward += reward
        self.saved_count += aggregate["lives_saved"]
        self.dead_count += aggregate["deaths"]
        self.panic_level = max(0.0, self.panic_level + aggregate["panic_delta"])
        self.trust_score = min(100.0, max(0.0, self.trust_score + aggregate["trust_delta"]))

        done = (
            self._all_casualties_handled()
            or self.step_count >= self.max_steps
            or self.panic_level >= self.panic_threshold
        )
        observations = self._all_observations()
        coordination_details = aggregate.get("coordination_details")
        info = {
            "reward_components": components,
            "outcome": aggregate,
            "metrics": self.metrics(),
            "reason": "Simultaneous multi-agent step executed.",
            "coordination": bool(coordination_details),
            "used_message": coordination_details["message_id"] if coordination_details else None,
            "sender_agent_id": coordination_details["sender_agent_id"] if coordination_details else None,
            "receiver_agent_id": coordination_details["receiver_agent_id"] if coordination_details else None,
            "message_id": coordination_details["message_id"] if coordination_details else None,
            "reward_breakdown": {
                "survival": components["survival_reward"],
                "time": components["time_penalty"],
                "coordination": components["coordination_reward"],
                "resource": components["resource_efficiency"],
                "misinfo": components["misinformation_penalty"],
            },
            "cause_effect": "; ".join(aggregate.get("system_effects", []))
            if aggregate.get("system_effects")
            else "Multi-agent local effects only.",
            "reward_change_reason": self._reward_change_reason(components),
            "dominant_system_factor": self._dominant_system_factor(components),
            "per_agent_outcomes": per_agent_outcomes,
            "validation_feedback": {"valid": True, "violations": []},
        }

        self.trajectory.append(
            StepLogModel(
                step=self.step_count,
                observation=observations,
                action={aid: model.model_dump() for aid, model in action_models.items()},
                reward=reward,
                outcome=info,
            ).model_dump()
        )
        return {"observations": observations, "reward": reward, "done": done, "info": info}

    def save_trajectory(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for step in self.trajectory:
                f.write(json.dumps(step) + "\n")

    def metrics(self) -> Dict[str, float]:
        response_avg = sum(self.response_time_samples) / max(1, len(self.response_time_samples))
        coordination_score = (100.0 * self.coordination_hits) / max(1, self.message_count)
        infra_damage = 100.0 - self.system_state["infrastructure_health"]
        return {
            "deaths": float(self.dead_count),
            "panic_level": float(self.panic_level),
            "trust_score": float(self.trust_score),
            "total_reward": float(self.total_reward),
            "response_time_avg": float(response_avg),
            "coordination_score": float(coordination_score),
            "misinformation_impact": float(self.misinformation_impact),
            "infrastructure_damage_index": float(infra_damage),
        }

    # Internal helpers
    def _validate_action(self, action: Dict[str, Any] | ActionModel) -> ActionModel:
        model = action if isinstance(action, ActionModel) else ActionModel.model_validate(action)
        if model.action_type not in self.ROLE_ACTIONS[model.agent_id]:
            raise ValueError(f"{model.agent_id} cannot perform action_type={model.action_type}")
        if tuple(model.target) in self.blocked_roads and model.action_type in {"dispatch", "route"}:
            raise ValueError("cannot dispatch/route directly into a blocked road cell")
        return model

    def _apply_action(self, action: ActionModel, detect_cooperation: bool = True) -> Dict[str, Any]:
        outcome = {
            "lives_saved": 0,
            "deaths": 0,
            "cooperation": False,
            "balanced_allocation": False,
            "overloaded": False,
            "misinformation": False,
            "panic_delta": 0.0,
            "trust_delta": 0.0,
            "progress": False,
            "coordination_details": None,
            "cooperation_confidence": 0.0,
            "response_time_delta": 0.0,
            "triage_conflict": False,
            "strategic_tradeoff": False,
        }
        actor = self.agents[action.agent_id]
        old_pos = tuple(actor["pos"])

        if action.action_type in {"dispatch", "route"}:
            actor["pos"] = self._step_towards(actor["pos"], action.target)
            response_delta = (
                abs(action.target[0] - old_pos[0]) + abs(action.target[1] - old_pos[1])
            ) * (1.0 + (len(self.blocked_roads) / max(1, self.grid_size)))
            response_delta += (1.0 - self.system_state["mobility_index"]) * 4.0
            self.response_time_samples.append(float(response_delta))
            outcome["response_time_delta"] = float(response_delta)

        if action.action_type == "dispatch":
            casualty = self._casualty_at(actor["pos"])
            if casualty and casualty["status"] == "waiting" and action.agent_id in {"medical_agent", "commander_agent"}:
                if action.agent_id == "medical_agent" and self.available_ambulances <= 0:
                    outcome["triage_conflict"] = True
                    outcome["panic_delta"] += 0.8
                    outcome["trust_delta"] -= 0.5
                else:
                    casualty["status"] = "treated"
                    outcome["lives_saved"] += 1
                    outcome["panic_delta"] -= 3.0
                    outcome["trust_delta"] += 2.0
                    outcome["progress"] = True
                    if action.agent_id == "medical_agent":
                        self.available_ambulances = max(0, self.available_ambulances - 1)
                        self.ambulance_cooldowns.append(2)
                    waiting = [c for c in self.casualties if c["status"] == "waiting"]
                    if waiting:
                        top_severity = max(int(c["severity"]) for c in waiting)
                        if int(casualty["severity"]) >= top_severity:
                            outcome["strategic_tradeoff"] = True
            if action.agent_id == "commander_agent":
                target_agent = action.metadata.get("assign_to")
                if target_agent in self.agents:
                    self.agents[target_agent]["assigned_task"] = {"target": action.target, "by": "commander_agent"}
                    outcome["progress"] = True

        elif action.action_type == "block":
            state = action.metadata.get("state", "blocked")
            if state == "open":
                self.blocked_roads.discard(tuple(action.target))
                outcome["progress"] = True
            else:
                self.blocked_roads.add(tuple(action.target))
                outcome["panic_delta"] += 0.5

        elif action.action_type == "allocate":
            amount = int(action.metadata.get("amount", 1))
            entity_type = action.metadata.get("entity", "hospital")
            target_entity = self._entity_at(action.target, entity_type)
            if target_entity is not None:
                target_entity["occupancy"] += max(0, amount)
                if target_entity["occupancy"] > target_entity["capacity"]:
                    outcome["overloaded"] = True
                    outcome["panic_delta"] += 2.0
                    outcome["trust_delta"] -= 1.5
                else:
                    cap = target_entity["capacity"]
                    fill = target_entity["occupancy"] / max(1, cap)
                    if 0.3 <= fill <= 0.8:
                        outcome["balanced_allocation"] = True
                        outcome["trust_delta"] += 1.0
                    outcome["progress"] = True

        elif action.action_type == "broadcast":
            text = str(action.metadata.get("text", "")).strip()
            truth = float(action.metadata.get("truth_score", 1.0))
            confidence = float(action.metadata.get("confidence", truth))
            message_id = f"m{self.message_counter}"
            self.message_counter += 1
            self.message_count += 1
            message = {
                "message_id": message_id,
                "sender": action.agent_id,
                "text": text,
                "target": tuple(action.target),
                "intent": str(action.metadata.get("intent", "coordination")),
                "confidence": max(0.0, min(1.0, confidence)),
                "timestamp": self.step_count,
                "truth_score": truth,
                "time_step": self.step_count,
                "used": False,
            }
            comm_failure_rate = float(self.scenario_profile.get("communication_failure_rate", 0.0))
            comm_integrity_factor = self.system_state["communication_integrity"] / 100.0
            if self.rng.random() <= comm_failure_rate * (1.2 - comm_integrity_factor):
                outcome["misinformation"] = True
                outcome["panic_delta"] += 1.5
                outcome["trust_delta"] -= 1.0
                outcome["progress"] = False
            else:
                self.messages.append(message)
            if truth < 0.5:
                outcome["misinformation"] = True
                outcome["panic_delta"] += 3.0
                outcome["trust_delta"] -= 3.0
                self.misinformation_impact += 1.0
            else:
                outcome["trust_delta"] += 0.5
                outcome["progress"] = True

        coordination_details = self._is_cooperation(action) if detect_cooperation else None
        outcome["cooperation"] = bool(coordination_details)
        outcome["coordination_details"] = coordination_details
        if coordination_details:
            self.coordination_hits += 1
            outcome["cooperation_confidence"] = float(coordination_details["effective_weight"])
        return outcome

    def _is_cooperation(self, action: ActionModel) -> Optional[Dict[str, Any]]:
        if action.action_type == "broadcast":
            return None
        trust_weight = self.trust_score / 100.0
        for message in reversed(self.messages[-10:]):
            if message["sender"] == action.agent_id:
                continue
            if self.step_count - message["time_step"] > 3:
                continue
            confidence = float(message.get("confidence", message.get("truth_score", 1.0)))
            effective_weight = confidence * trust_weight
            if tuple(message["target"]) == tuple(action.target) and effective_weight >= 0.45:
                message["used"] = True
                return {
                    "sender_agent_id": message["sender"],
                    "receiver_agent_id": action.agent_id,
                    "message_id": message.get("message_id", "unknown"),
                    "effective_weight": effective_weight,
                }
        return None

    def _explain_action(self, action: ActionModel, outcome: Dict[str, Any]) -> str:
        explicit_reason = str(action.metadata.get("reason", "")).strip()
        if explicit_reason:
            return explicit_reason
        if outcome.get("cooperation"):
            return "Action follows a recently verified coordination message."
        if action.action_type == "dispatch":
            casualty = self._casualty_at(tuple(action.target))
            if casualty and casualty.get("status") == "waiting":
                if int(casualty.get("severity", 0)) >= 3:
                    return "High severity casualty detected nearby."
                return "Casualty detected and dispatch initiated."
            return "Dispatching to probable incident location."
        if action.action_type == "broadcast":
            truth = float(action.metadata.get("truth_score", 1.0))
            if truth < 0.5:
                return "Broadcast had low confidence and increased panic."
            return "Broadcasting verified coordination signal."
        if action.action_type == "allocate":
            if outcome.get("overloaded"):
                return "Resource allocation exceeded capacity."
            if outcome.get("balanced_allocation"):
                return "Balanced resource allocation performed."
            return "Adjusting resource distribution."
        if action.action_type == "block":
            state = action.metadata.get("state", "blocked")
            return "Road opened to restore mobility." if state == "open" else "Road blocked to contain risk."
        return "Routing toward high-priority operational area."

    def generate_dynamic_events(self) -> List[Dict[str, Any]]:
        profile = self.scenario_profile
        generated: List[Dict[str, Any]] = []

        if self.scenario == "earthquake" and self.rng.random() < float(profile.get("aftershock_probability", 0.0)):
            event = {"type": "aftershock", "location": (self.rng.randint(0, 9), self.rng.randint(0, 9)), "remaining": 3}
            self.active_effects.append(event)
            generated.append(event)
        if self.rng.random() < float(profile.get("road_block_probability", 0.0)) * 0.4:
            event = {"type": "bridge_collapse", "location": (self.rng.randint(0, 9), self.rng.randint(0, 9)), "remaining": 4}
            self.active_effects.append(event)
            generated.append(event)
        if self.scenario == "blackout" and self.rng.random() < float(profile.get("communication_failure_rate", 0.0)):
            event = {"type": "communication_failure", "remaining": 3}
            self.active_effects.append(event)
            generated.append(event)
        if self.rng.random() < 0.06:
            event = {"type": "misinformation_burst", "remaining": 2}
            self.active_effects.append(event)
            generated.append(event)
        if self.rng.random() < 0.05:
            event = {"type": "fuel_shortage_spike", "remaining": 3}
            self.active_effects.append(event)
            generated.append(event)

        if generated:
            self.event_log.extend([dict(e, step=self.step_count) for e in generated])
        return generated

    def apply_global_time_effects(self) -> Dict[str, Any]:
        effects: List[str] = []
        panic_delta = 0.0
        trust_delta = 0.0
        deaths = 0
        profile = self.scenario_profile

        if self.ambulance_cooldowns:
            next_cooldowns: List[int] = []
            for remaining in self.ambulance_cooldowns:
                rem = remaining - 1
                if rem <= 0:
                    self.available_ambulances += 1
                else:
                    next_cooldowns.append(rem)
            self.ambulance_cooldowns = next_cooldowns

        # message expiry
        self.messages = [m for m in self.messages if self.step_count - int(m.get("timestamp", m.get("time_step", 0))) <= self.message_ttl]

        # panic propagation from high-severity districts + neighbors
        growth = float(profile.get("panic_growth_rate", 1.5)) * 0.05
        for casualty in self.casualties:
            if casualty["status"] != "waiting":
                continue
            cx, cy = casualty["pos"]
            local = growth * float(casualty["severity"])
            self.district_panic[(cx, cy)] = self.district_panic.get((cx, cy), 0.0) + local
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    self.district_panic[(nx, ny)] = self.district_panic.get((nx, ny), 0.0) + local * 0.35
            panic_delta += local * 0.4
        if panic_delta > 0:
            effects.append("Panic propagated from active casualty zones.")

        # trust dynamics from misinformation/corrections
        recent = self.messages[-8:]
        low_conf = any(float(m.get("confidence", m.get("truth_score", 1.0))) < 0.5 for m in recent)
        high_conf = any(float(m.get("confidence", m.get("truth_score", 1.0))) >= 0.8 for m in recent)
        if low_conf:
            trust_delta -= 0.8 * float(profile.get("trust_decay_rate", 1.0))
            self.misinformation_impact += 0.2
            effects.append("Trust decayed due to low-confidence communication.")
        elif high_conf:
            trust_delta += 0.4
            effects.append("Trust improved due to verified communication.")

        # resource degradation
        self.fuel_level = max(0.0, self.fuel_level - 0.25)
        if any(c["status"] == "waiting" for c in self.casualties):
            for hospital in self.hospitals:
                hospital["occupancy"] += float(profile.get("hospital_overload_rate", 1.0)) * 0.02
        if self.fuel_level < 35:
            self.system_state["mobility_index"] = max(0.25, self.system_state["mobility_index"] - 0.02)
            effects.append("Fuel degradation reduced mobility.")

        # active event effects with duration
        remaining_effects = []
        for effect in self.active_effects:
            etype = effect["type"]
            if etype == "aftershock":
                panic_delta += 0.9
                self.system_state["infrastructure_health"] -= 0.6
                location = tuple(effect["location"])
                self.blocked_roads.add(location)
            elif etype == "bridge_collapse":
                location = tuple(effect["location"])
                self.blocked_roads.add(location)
                self.system_state["mobility_index"] = max(0.2, self.system_state["mobility_index"] - 0.03)
            elif etype == "misinformation_burst":
                trust_delta -= 1.2
                panic_delta += 0.6
                self.misinformation_impact += 0.5
            elif etype == "communication_failure":
                self.system_state["communication_integrity"] -= 1.4
                trust_delta -= 0.4
            elif etype == "fuel_shortage_spike":
                self.fuel_level = max(0.0, self.fuel_level - 1.2)
                self.system_state["mobility_index"] = max(0.15, self.system_state["mobility_index"] - 0.04)
            effect["remaining"] -= 1
            if effect["remaining"] > 0:
                remaining_effects.append(effect)
        self.active_effects = remaining_effects

        # delayed death pressure from overload
        overload = self._hospital_overload_ratio()
        if overload > 0.1:
            for casualty in self.casualties:
                if casualty["status"] == "waiting" and casualty["time_waiting"] >= 4 and self.rng.random() < overload * 0.08:
                    casualty["status"] = "dead"
                    deaths += 1
            if deaths > 0:
                effects.append("Hospital overload increased delayed mortality.")

        self.system_state["infrastructure_health"] -= (len(self.blocked_roads) / max(1, self.grid_size * 2)) * 0.1
        self.system_state["communication_integrity"] = max(0.0, self.system_state["communication_integrity"])
        self.system_state["infrastructure_health"] = max(0.0, self.system_state["infrastructure_health"])
        self.system_state["mobility_index"] = max(
            0.1,
            1.0 - (len(self.blocked_roads) / float(max(1, self.grid_size * self.grid_size))) - (0.15 if self.fuel_level < 30 else 0.0),
        )

        return {"panic_delta": panic_delta, "trust_delta": trust_delta, "deaths": deaths, "effects": effects}

    def _hospital_overload_ratio(self) -> float:
        overload = 0.0
        for hospital in self.hospitals:
            cap = max(1.0, float(hospital["capacity"]))
            overload += max(0.0, float(hospital["occupancy"]) - cap) / cap
        return overload / max(1, len(self.hospitals))

    def _reward_change_reason(self, components: Dict[str, float]) -> str:
        name, value = max(components.items(), key=lambda item: abs(item[1]))
        if value >= 0:
            return f"Reward increased mostly due to {name}."
        return f"Reward dropped mostly due to {name}."

    def _dominant_system_factor(self, components: Dict[str, float]) -> str:
        mapping = {
            "survival_reward": "medical-outcome",
            "time_penalty": "temporal-delay",
            "coordination_reward": "inter-agent-coordination",
            "resource_efficiency": "resource-network",
            "misinformation_penalty": "information-integrity",
            "long_term_stability_reward": "system-stability",
            "infrastructure_recovery_reward": "infrastructure-state",
            "coordination_efficiency_reward": "trust-weighted-communication",
            "trust_recovery_reward": "public-trust-dynamics",
            "triage_conflict_penalty": "capacity-triage-conflict",
            "strategic_tradeoff_reward": "strategic-prioritization",
        }
        name, _ = max(components.items(), key=lambda item: abs(item[1]))
        return mapping.get(name, name)

    def _advance_world_dynamics(self) -> Dict[str, int]:
        deaths = 0
        overload_ratio = self._hospital_overload_ratio()
        for casualty in self.casualties:
            if casualty["status"] != "waiting":
                continue
            casualty["time_waiting"] += 1
            death_threshold = 8 - casualty["severity"]
            if overload_ratio > 0.0:
                death_threshold -= int(overload_ratio * 2)
            if casualty["time_waiting"] >= max(2, death_threshold):
                casualty["status"] = "dead"
                deaths += 1
                self.system_state["infrastructure_health"] -= 0.6
        return {"deaths": deaths, "lives_saved": 0}

    def _ignored_task_penalty(self, progress: bool) -> bool:
        open_tasks = any(c["status"] == "waiting" for c in self.casualties)
        if open_tasks and not progress:
            self.no_progress_steps += 1
        else:
            self.no_progress_steps = 0
        return self.no_progress_steps >= 2

    def _reward_components(
        self,
        lives_saved: int,
        deaths: int,
        cooperation: bool,
        balanced_allocation: bool,
        overloaded: bool,
        misinformation: bool,
        repeated_action: bool,
        ignored_tasks: bool,
        cooperation_confidence: float,
        prev_snapshot: Dict[str, float],
        triage_conflict: bool = False,
        strategic_tradeoff: bool = False,
    ) -> Dict[str, float]:
        panic_delta = prev_snapshot["panic_level"] - self.panic_level
        trust_delta = self.trust_score - prev_snapshot["trust_score"]
        infra_delta = self.system_state["infrastructure_health"] - prev_snapshot["infrastructure_health"]
        death_delta = prev_snapshot["deaths"] - self.dead_count
        long_term_stability = 0.8 * panic_delta + 1.2 * death_delta
        infra_recovery = 0.5 * infra_delta
        coordination_eff = (10.0 * cooperation_confidence) if cooperation else (-2.0 if self.trust_score < 35 else 0.0)
        trust_recovery = 0.4 * trust_delta
        return {
            "survival_reward": float(50 * lives_saved - 100 * deaths),
            "time_penalty": -2.0,
            "coordination_reward": float(10.0 * cooperation_confidence) if cooperation else 0.0,
            "resource_efficiency": 10.0 if balanced_allocation else (-20.0 if overloaded else 0.0),
            "misinformation_penalty": -15.0 if misinformation else 0.0,
            "repeated_action_penalty": -5.0 if repeated_action else 0.0,
            "ignored_task_penalty": -8.0 if ignored_tasks else 0.0,
            "long_term_stability_reward": float(long_term_stability),
            "infrastructure_recovery_reward": float(infra_recovery),
            "coordination_efficiency_reward": float(coordination_eff),
            "trust_recovery_reward": float(trust_recovery),
            "triage_conflict_penalty": -12.0 if triage_conflict else 0.0,
            "strategic_tradeoff_reward": 8.0 if strategic_tradeoff else 0.0,
        }

    def _weighted_reward(self, components: Dict[str, float]) -> float:
        w = self.reward_weights
        return (
            w.survival * components["survival_reward"]
            + w.time_penalty * components["time_penalty"]
            + w.coordination * components["coordination_reward"]
            + w.resource_efficiency * components["resource_efficiency"]
            + w.misinformation * components["misinformation_penalty"]
            + w.repeated_action * components["repeated_action_penalty"]
            + w.ignored_tasks * components["ignored_task_penalty"]
            + w.long_term_stability * components["long_term_stability_reward"]
            + w.infrastructure_recovery * components["infrastructure_recovery_reward"]
            + w.coordination_efficiency * components["coordination_efficiency_reward"]
            + w.trust_recovery * components["trust_recovery_reward"]
            + w.triage_conflict * components["triage_conflict_penalty"]
            + w.strategic_tradeoff * components["strategic_tradeoff_reward"]
        )

    def _all_casualties_handled(self) -> bool:
        return all(c["status"] in {"treated", "dead"} for c in self.casualties)

    def _all_observations(self) -> Dict[str, Dict[str, Any]]:
        observations = {aid: self._observation_for(aid) for aid in AGENT_IDS}
        for obs in observations.values():
            ObservationModel.model_validate(obs)
        return observations

    def _observation_for(self, agent_id: str, radius: int = 3) -> Dict[str, Any]:
        ax, ay = self.agents[agent_id]["pos"]

        def visible(pos: Tuple[int, int]) -> bool:
            return abs(pos[0] - ax) + abs(pos[1] - ay) <= radius

        visible_events = []
        for event in self.events:
            if event.get("location") and visible(event["location"]):
                visible_events.append(copy.deepcopy(event))
        for casualty in self.casualties:
            if casualty["status"] == "waiting" and visible(casualty["pos"]):
                visible_events.append(
                    {
                        "type": "casualty",
                        "id": casualty["id"],
                        "pos": casualty["pos"],
                        "severity": casualty["severity"],
                    }
                )
        for road in self.blocked_roads:
            if visible(road):
                visible_events.append({"type": "blocked_road", "pos": road})

        local_hospitals = [h for h in self.hospitals if visible(h["pos"])]
        local_shelters = [s for s in self.shelters if visible(s["pos"])]
        nearby_agents = {
            aid: {"pos": data["pos"], "assigned_task": data["assigned_task"]}
            for aid, data in self.agents.items()
            if aid != agent_id and visible(data["pos"])
        }
        messages = [
            {
                "message_id": m.get("message_id"),
                "sender": m["sender"],
                "text": m["text"],
                "target": m["target"],
                "intent": m.get("intent", "coordination"),
                "confidence": m.get("confidence", m.get("truth_score", 1.0)),
                "timestamp": m.get("timestamp", m.get("time_step", 0)),
                "time_step": m["time_step"],
            }
            for m in self.messages[-8:]
            if visible(tuple(m["target"])) or m["sender"] == "commander_agent"
        ]
        decision_context = self._decision_context_for(agent_id, visible_events, messages)
        return {
            "visible_events": visible_events,
            "resource_status": {
                "hospitals": copy.deepcopy(local_hospitals),
                "shelters": copy.deepcopy(local_shelters),
                "local_blocked_roads": [r for r in self.blocked_roads if visible(r)],
            },
            "agent_status": {
                "self": copy.deepcopy(self.agents[agent_id]),
                "nearby_agents": nearby_agents,
                "panic_level_estimate": self.panic_level,
                "mobility_index": self.system_state["mobility_index"],
                "communication_integrity": self.system_state["communication_integrity"],
            },
            "messages": messages,
            "decision_context": decision_context,
            "time_step": self.step_count,
        }

    def _spawn_point(self, agent_id: str) -> Tuple[int, int]:
        mapping = {
            "medical_agent": (0, 0),
            "police_agent": (0, 9),
            "logistics_agent": (9, 0),
            "communication_agent": (9, 9),
            "commander_agent": (5, 0),
        }
        return mapping[agent_id]

    def _step_towards(self, src: Tuple[int, int], dst: Tuple[int, int]) -> Tuple[int, int]:
        if self.fuel_level <= 0:
            return src
        sx, sy = src
        tx, ty = dst
        nx, ny = sx, sy
        if sx < tx:
            nx += 1
        elif sx > tx:
            nx -= 1
        elif sy < ty:
            ny += 1
        elif sy > ty:
            ny -= 1
        upper = self.grid_size - 1
        candidate = (max(0, min(upper, nx)), max(0, min(upper, ny)))
        mobility_index = self.system_state["mobility_index"]
        if self.rng.random() > mobility_index:
            return src
        self.fuel_level = max(0.0, self.fuel_level - (1.0 + (0.4 if self.fuel_level < 20 else 0.0)))
        return src if candidate in self.blocked_roads else candidate

    def _casualty_at(self, pos: Tuple[int, int]) -> Optional[Dict[str, Any]]:
        for casualty in self.casualties:
            if tuple(casualty["pos"]) == tuple(pos):
                return casualty
        return None

    def _entity_at(self, pos: Tuple[int, int], entity_type: str) -> Optional[Dict[str, Any]]:
        entities = self.hospitals if entity_type == "hospital" else self.shelters
        for entity in entities:
            if tuple(entity["pos"]) == tuple(pos):
                return entity
        return None

    def _decision_context_for(
        self, agent_id: str, visible_events: List[Dict[str, Any]], messages: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        waiting_casualties = [e for e in visible_events if e.get("type") == "casualty"]
        waiting_casualties = sorted(
            waiting_casualties,
            key=lambda e: (-int(e.get("severity", 0)), e["pos"][0], e["pos"][1]),
        )
        critical_zones = [c["pos"] for c in waiting_casualties[:3]]
        resource_gaps = []
        for hospital in self.hospitals:
            gap = float(hospital["occupancy"]) - float(hospital["capacity"])
            if gap > 0:
                resource_gaps.append(
                    {"entity": "hospital", "id": hospital["id"], "pos": hospital["pos"], "overload": gap}
                )
        recommended_actions: List[Dict[str, Any]] = []
        if critical_zones:
            best_target = critical_zones[0]
            recommended_actions.append(
                {
                    "agent_id": agent_id,
                    "action_type": "dispatch" if agent_id in {"medical_agent", "commander_agent"} else "route",
                    "target": list(best_target),
                    "why": "highest_severity_first",
                }
            )
        if agent_id == "communication_agent" and critical_zones:
            recommended_actions.append(
                {
                    "agent_id": agent_id,
                    "action_type": "broadcast",
                    "target": list(critical_zones[0]),
                    "why": "coordination_signal",
                }
            )
        if resource_gaps and agent_id in {"logistics_agent", "commander_agent"}:
            recommended_actions.append(
                {
                    "agent_id": agent_id,
                    "action_type": "allocate",
                    "target": list(resource_gaps[0]["pos"]),
                    "why": "resource_gap",
                }
            )
        risk_zones = [event["pos"] for event in visible_events if event.get("type") == "blocked_road"]
        return {
            "critical_zones": critical_zones,
            "risk_zones": risk_zones,
            "resource_gaps": resource_gaps,
            "recommended_actions": recommended_actions,
            "message_pressure": len(messages),
            "available_ambulances": self.available_ambulances,
            "fuel_level": self.fuel_level,
        }
