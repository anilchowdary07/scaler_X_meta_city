from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field

from compare import compare_policies
from environment import CrisisWorldEnv
from models import ActionModel, ResetRequest
from policies import improved_policy
from train_grpo import load_training_artifacts

app = FastAPI(title="CrisisWorld OpenEnv API", version="1.0.0")
env = CrisisWorldEnv()
env_lock = asyncio.Lock()
last_evaluation_summary: Optional[Dict[str, Any]] = None


class BurstRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: int = Field(ge=1, le=500)


class StepMultiRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actions: Dict[str, Dict[str, Any]]


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {"status": "ok"}


@app.post("/reset")
async def reset(req: ResetRequest) -> Dict[str, Any]:
    async with env_lock:
        observations = env.reset(level=req.level, seed=req.seed)
    return {"observations": observations, "metrics": env.metrics()}


@app.post("/step")
async def step(action: ActionModel) -> Dict[str, Any]:
    try:
        async with env_lock:
            result = env.step(action)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/step-multi")
async def step_multi(req: StepMultiRequest) -> Dict[str, Any]:
    try:
        async with env_lock:
            result = env.step_multi(req.actions)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/state")
async def state() -> Dict[str, Any]:
    async with env_lock:
        return env.state()


@app.get("/metrics")
async def metrics() -> Dict[str, float]:
    async with env_lock:
        return env.metrics()


@app.get("/trajectory")
async def trajectory() -> Dict[str, Any]:
    async with env_lock:
        return {"trajectory": env.trajectory}


@app.get("/compare")
async def compare(
    level: int = 2,
    seed: int = 42,
    max_steps: Optional[int] = None,
    include_ollama: bool = False,
    ollama_model: str = "llama3",
) -> Dict[str, Any]:
    global last_evaluation_summary
    result = compare_policies(
        level=level,
        seed=seed,
        max_steps=max_steps,
        include_trajectory=False,
        include_ollama=include_ollama,
        ollama_model=ollama_model,
    )
    last_evaluation_summary = result
    return result


@app.get("/evaluation")
async def evaluation() -> Dict[str, Any]:
    if last_evaluation_summary is None:
        return {"status": "empty", "detail": "No evaluation has been run yet."}
    return last_evaluation_summary


@app.get("/rewards-history")
async def rewards_history(output_dir: str = "checkpoints/crisisworld-grpo") -> Dict[str, Any]:
    artifacts = load_training_artifacts(output_dir=output_dir)
    return artifacts


@app.post("/burst")
async def burst(req: BurstRequest) -> Dict[str, Any]:
    global last_evaluation_summary
    results = []
    async with env_lock:
        observations = env._all_observations()
        for i in range(req.steps):
            acting_agent = list(observations.keys())[i % len(observations)]
            obs = observations[acting_agent]
            action = improved_policy(obs)
            try:
                result = env.step(action)
            except ValueError:
                self_pos = obs["agent_status"]["self"]["pos"]
                fallback = {
                    "agent_id": acting_agent,
                    "action_type": "route",
                    "target": [int(self_pos[0]), int(self_pos[1])],
                    "metadata": {"reason": "Burst fallback route"},
                }
                result = env.step(fallback)
            results.append(result)
            observations = result["observations"]
            if result["done"]:
                break
        last_evaluation_summary = {
            "mode": "burst",
            "steps_executed": len(results),
            "metrics": env.metrics(),
        }
    return {"results": results, "summary": last_evaluation_summary}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            payload = await ws.receive_json()
            msg_type = payload.get("type")
            if msg_type == "reset":
                req = ResetRequest.model_validate(payload.get("payload", {}))
                async with env_lock:
                    observations = env.reset(level=req.level, seed=req.seed)
                    metrics = env.metrics()
                await ws.send_json({"type": "reset_result", "observations": observations, "metrics": metrics})
            elif msg_type == "step":
                action = ActionModel.model_validate(payload.get("payload", {}))
                async with env_lock:
                    result = env.step(action)
                await ws.send_json({"type": "step_result", **result})
            elif msg_type == "state":
                async with env_lock:
                    current_state = env.state()
                await ws.send_json({"type": "state_result", "state": current_state})
            else:
                await ws.send_json({"type": "error", "detail": f"Unsupported type: {msg_type}"})
    except WebSocketDisconnect:
        return
    except Exception as exc:  # surface explicit runtime errors to client
        await ws.send_json({"type": "error", "detail": str(exc)})
        await ws.close(code=1011)
