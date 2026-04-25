from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from environment import CrisisWorldEnv
from models import AGENT_IDS


def observation_to_prompt(observation: Dict[str, Any], agent_id: str) -> str:
    return (
        "You are controlling an emergency-response RL policy.\n"
        "Return ONLY valid JSON with keys: agent_id, action_type, target, metadata.\n"
        f"agent_id must be '{agent_id}'.\n"
        f"Observation:\n{json.dumps(observation, ensure_ascii=True)}"
    )


def build_prompt_dataset(samples: int = 256, level: int = 2, seed: int = 123) -> Any:
    from datasets import Dataset

    env = CrisisWorldEnv(seed=seed)
    rows: List[Dict[str, str]] = []
    for i in range(samples):
        env.reset(level=level, seed=seed + i)
        for agent_id in AGENT_IDS:
            obs = env._observation_for(agent_id)
            rows.append({"prompt": observation_to_prompt(obs, agent_id)})
    return Dataset.from_list(rows)


@dataclass
class CrisisWorldReward:
    level: int = 2
    horizon: int = 20
    seed: int = 1234

    def __post_init__(self) -> None:
        self.rewards_log: List[float] = []

    def _fallback_action(self, agent_id: str) -> Dict[str, Any]:
        return {
            "agent_id": agent_id,
            "action_type": "route",
            "target": [5, 5],
            "metadata": {},
        }

    def _parse_action(self, completion_text: str, prompt_text: str) -> Dict[str, Any]:
        try:
            action = json.loads(completion_text.strip())
            if not isinstance(action, dict):
                raise ValueError("completion must decode to object")
            return action
        except Exception:
            marker = "agent_id must be '"
            start = prompt_text.find(marker)
            agent_id = "commander_agent"
            if start != -1:
                start += len(marker)
                end = prompt_text.find("'", start)
                agent_id = prompt_text[start:end]
            return self._fallback_action(agent_id)

    def __call__(self, completions: List[str], prompts: List[str], **_: Any) -> List[float]:
        reward_values: List[float] = []
        for idx, completion in enumerate(completions):
            env = CrisisWorldEnv(seed=self.seed + idx)
            env.reset(level=self.level, seed=self.seed + idx)
            action = self._parse_action(completion, prompts[idx])
            total = 0.0
            for _step in range(self.horizon):
                try:
                    step_result = env.step(action)
                except Exception:
                    total -= 25.0
                    step_result = {"done": True}
                total += float(step_result.get("reward", 0.0))
                if step_result.get("done", False):
                    break
                # Basic cooperative baseline for rollouts:
                action = {
                    "agent_id": "medical_agent",
                    "action_type": "dispatch",
                    "target": [5, 5],
                    "metadata": {},
                }
            reward_values.append(total)
            self.rewards_log.append(total)
        return reward_values


def train(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    output_dir: str = "checkpoints/crisisworld-grpo",
    samples: int = 256,
    level: int = 2,
) -> None:
    from trl import GRPOConfig, GRPOTrainer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dataset = build_prompt_dataset(samples=samples, level=level)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = None
    use_unsloth = os.getenv("CRISISWORLD_USE_UNSLOTH", "0") == "1"
    if use_unsloth:
        try:
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=1024,
                load_in_4bit=True,
            )
        except Exception:
            model = None
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(model_name)

    reward_fn = CrisisWorldReward(level=level)
    def crisisworld_reward(completions: List[str], prompts: List[str], **kwargs: Any) -> List[float]:
        return reward_fn(completions=completions, prompts=prompts, **kwargs)

    config = GRPOConfig(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=4,
        generation_batch_size=4,
        learning_rate=5e-6,
        num_train_epochs=1,
        max_prompt_length=768,
        max_completion_length=128,
        logging_steps=10,
        save_steps=50,
        save_total_limit=3,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        reward_funcs=[crisisworld_reward],
        args=config,
    )
    trainer.train()
    trainer.save_model(output_dir)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    rewards_path = output_path / "reward_history.json"
    rewards_path.write_text(
        json.dumps({"rewards": reward_fn.rewards_log}, indent=2),
        encoding="utf-8",
    )

    metadata_path = output_path / "checkpoint_metadata.json"
    metadata = {
        "model_name": model_name,
        "level": level,
        "samples": samples,
        "num_prompts": len(dataset),
        "output_dir": output_dir,
        "config": {
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 4,
            "num_generations": 4,
            "generation_batch_size": 4,
            "learning_rate": 5e-6,
            "num_train_epochs": 1,
            "max_prompt_length": 768,
            "max_completion_length": 128,
            "logging_steps": 10,
            "save_steps": 50,
            "save_total_limit": 3,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_training_artifacts(output_dir: str = "checkpoints/crisisworld-grpo") -> Dict[str, Any]:
    output_path = Path(output_dir)
    rewards_path = output_path / "reward_history.json"
    metadata_path = output_path / "checkpoint_metadata.json"
    payload: Dict[str, Any] = {
        "output_dir": output_dir,
        "reward_history": None,
        "checkpoint_metadata": None,
    }
    if rewards_path.exists():
        payload["reward_history"] = json.loads(rewards_path.read_text(encoding="utf-8"))
    if metadata_path.exists():
        payload["checkpoint_metadata"] = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload["available"] = {
        "reward_history": rewards_path.exists(),
        "checkpoint_metadata": metadata_path.exists(),
    }
    return payload


if __name__ == "__main__":
    train()
