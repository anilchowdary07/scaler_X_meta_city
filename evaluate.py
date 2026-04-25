from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from environment import CrisisWorldEnv
from models import AGENT_IDS

PolicyFn = Callable[[Dict[str, Any]], Dict[str, Any]]


def _fallback_action(agent_id: str, self_pos: List[int] | tuple[int, int]) -> Dict[str, Any]:
    sx, sy = int(self_pos[0]), int(self_pos[1])
    return {
        "agent_id": agent_id,
        "action_type": "route",
        "target": [sx, sy],
        "metadata": {"reason": "Evaluation fallback route"},
    }


def evaluate_episode(
    policy_fn: PolicyFn,
    *,
    level: int,
    seed: int,
    max_steps: Optional[int] = None,
    include_trajectory: bool = False,
) -> Dict[str, Any]:
    env = CrisisWorldEnv(seed=seed, max_steps=max_steps or 100)
    observations = env.reset(level=level, seed=seed)

    reward_per_step: List[float] = []
    done = False
    step_index = 0

    while not done:
        agent_id = AGENT_IDS[step_index % len(AGENT_IDS)]
        obs = observations[agent_id]
        action = policy_fn(obs)
        try:
            result = env.step(action)
        except ValueError:
            result = env.step(_fallback_action(agent_id, obs["agent_status"]["self"]["pos"]))
        observations = result["observations"]
        reward_per_step.append(float(result["reward"]))
        done = bool(result["done"])
        step_index += 1
        if max_steps is not None and step_index >= max_steps:
            break

    metrics = env.metrics()
    summary: Dict[str, Any] = {
        "level": level,
        "seed": seed,
        "total_reward": float(metrics["total_reward"]),
        "deaths": float(metrics["deaths"]),
        "panic_level": float(metrics["panic_level"]),
        "steps": int(step_index),
        "reward_per_step": reward_per_step,
    }
    if include_trajectory:
        summary["trajectory"] = env.trajectory
    return summary
