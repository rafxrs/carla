"""Frozen-policy evaluation on held-out boards with individual game records."""

import csv
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch

from carla.agents import make_agent
from carla.config.loader import from_dict
from carla.config.schema import ExperimentConfig
from carla.engine.actions import ActionType
from carla.engine.rng import derive_seed
from carla.engine.state import Phase
from carla.envs.action_space import decode_action
from carla.envs.catan_env import CatanEnv
from carla.eval.metrics import wilson_interval
from carla.models.base import batch_observations
from carla.models.factory import build_policy
from carla.rl.checkpoint import isolated_rng
from carla.rl.metrics import ACTION_FIELDS, EVALUATION_FIELDS, PHASE_ACTION_FIELDS
from carla.utils.logging import CsvJournal


@dataclass(frozen=True)
class PolicyEvaluation:
    opponent: str
    games: int
    wins: int
    win_rate: float
    ci_low: float
    ci_high: float
    mean_vp: float
    records: list[dict] = field(default_factory=list)


@torch.no_grad()
def evaluate_policy(
    policy,
    config: ExperimentConfig,
    *,
    opponent: str = "heuristic",
    boards: int = 10,
    seed: int = 10_000,
    deterministic: bool = True,
) -> PolicyEvaluation:
    """Each held-out board is played in all four seats; RNG and module modes are restored."""
    from carla.agents.registry import is_agent_name

    if not is_agent_name(opponent) or boards <= 0:
        raise ValueError("evaluation needs a registered opponent agent and positive boards")
    if config.model.encoder not in ("mlp", "gnn"):
        raise ValueError("this evaluator supports MLP/GNN policies only")
    modes = [(module, module.training) for module in policy.modules()]
    device = next(policy.parameters()).device
    records = []
    try:
        policy.eval()
        with isolated_rng(seed):
            for board in range(boards):
                game_seed = derive_seed(seed, "evaluation-board", board)
                for seat in range(4):
                    env = CatanEnv(
                        config.engine,
                        replace(config.env, learner_seat=seat),
                        [make_agent(opponent) for _ in range(3)],
                    )
                    try:
                        obs, _ = env.reset(seed=game_seed)
                        done, reward_sum, decisions = False, 0.0, 0
                        actions = Counter()
                        state = policy.initial_state(1, device)
                        while not done:
                            batch = batch_observations([obs], device=device)
                            out = policy(batch, state)
                            state = out.state
                            heads = out.distribution(batch["masks"]).sample(
                                deterministic=deterministic
                            )
                            selected = heads[0].cpu().numpy()
                            action = decode_action(selected, seat)
                            phase = env.game.phase
                            field = f"action_{action.type.name.lower()}"
                            if field in ACTION_FIELDS:
                                actions[field] += 1
                            if phase == Phase.MAIN:
                                actions["main_decisions"] += 1
                                main_field = f"main_{action.type.name.lower()}"
                                if main_field in PHASE_ACTION_FIELDS:
                                    actions[main_field] += 1
                            elif (
                                phase == Phase.ROAD_BUILDING
                                and action.type == ActionType.BUILD_ROAD
                            ):
                                actions["road_building_roads"] += 1
                            elif (
                                phase == Phase.TRADE_RESPONSE
                                and action.type == ActionType.PROPOSE_TRADE
                            ):
                                actions["counteroffers"] += 1
                            if action.type == ActionType.PROPOSE_TRADE:
                                assert action.trade is not None
                                if max(sum(action.trade.give), sum(action.trade.receive)) > 1:
                                    actions["action_multi_card_offer"] += 1
                                    if phase == Phase.MAIN:
                                        actions["main_multi_card_offer"] += 1
                                    elif phase == Phase.TRADE_RESPONSE:
                                        actions["multi_card_counteroffers"] += 1
                            obs, reward, terminated, truncated, info = env.step(selected)
                            reward_sum += reward
                            decisions += 1
                            done = terminated or truncated
                        winner = info["winner"]
                        records.append(
                            {
                                "eval_seed": seed,
                                "board": board,
                                "game_seed": env.game.seed,
                                "seat": seat,
                                "opponent": opponent,
                                "mode": "greedy" if deterministic else "sampled",
                                "outcome": (
                                    "truncated"
                                    if truncated
                                    else ("win" if winner == seat else "loss")
                                ),
                                "winner": -1 if winner is None else winner,
                                "return": reward_sum,
                                "learner_decisions": decisions,
                                "turns": env.game.turn,
                                "victory_points": env.game.victory_points(seat),
                                **{field: actions[field] for field in ACTION_FIELDS},
                                **{field: actions[field] for field in PHASE_ACTION_FIELDS},
                            }
                        )
                    finally:
                        env.close()
    finally:
        for module, training in modes:
            module.training = training
    wins = sum(record["outcome"] == "win" for record in records)
    low, high = wilson_interval(wins, len(records))
    return PolicyEvaluation(
        opponent,
        len(records),
        wins,
        wins / len(records),
        low,
        high,
        sum(r["victory_points"] for r in records) / len(records),
        records,
    )


def evaluate_checkpoint(
    checkpoint: str | Path,
    *,
    opponent: str = "heuristic",
    boards: int = 10,
    seed: int = 10_000,
    deterministic: bool = True,
) -> PolicyEvaluation:
    with isolated_rng():
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if data.get("config") is None:
            raise ValueError("checkpoint has no experiment config")
        config = from_dict(ExperimentConfig, data["config"])
        policy = build_policy(config.model)
        policy.load_state_dict(data["policy"])
        return evaluate_policy(
            policy, config, opponent=opponent, boards=boards, seed=seed, deterministic=deterministic
        )


def export_evaluation(
    checkpoint: Path, result: PolicyEvaluation, path: Path, *, split: str = "test"
) -> None:
    """Export final tests separately so subsequent training resume cannot truncate them."""
    if path.name == "evaluation_games.csv":
        raise ValueError("use a separate export, e.g. evaluation_test_games.csv")
    checkpoint, path = checkpoint.resolve(), path.resolve()
    run = checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else checkpoint.parent
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = from_dict(ExperimentConfig, data["config"])
    if (
        split == "test"
        and cfg.eval.every_env_steps
        and any(r["eval_seed"] == cfg.eval.seed for r in result.records)
    ):
        raise ValueError(
            "test seed must differ from the training validation seed; pass --seed 20000"
        )
    existing = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            existing = list(csv.DictReader(stream))
    checkpoint_name = checkpoint.relative_to(run).as_posix()
    keys = {
        (
            r["checkpoint"],
            r["split"],
            r["opponent"],
            r["mode"],
            int(r["eval_seed"]),
            int(r["board"]),
            int(r["seat"]),
        )
        for r in existing
    }
    if any(
        (checkpoint_name, split, r["opponent"], r["mode"], r["eval_seed"], r["board"], r["seat"])
        in keys
        for r in result.records
    ):
        raise ValueError("evaluation export already contains these checkpoint/games")
    path.parent.mkdir(parents=True, exist_ok=True)
    journal = CsvJournal(path, EVALUATION_FIELDS, len(existing))
    state = data.get("training_state") or {}
    for record in result.records:
        journal.write(
            {
                "update": data["counters"]["updates"],
                "env_steps": data["counters"]["env_steps"],
                "evaluation_target": data["counters"]["env_steps"],
                "training_seconds": state.get("training_seconds", 0.0),
                "wall_seconds": state.get("wall_seconds", 0.0),
                "checkpoint": checkpoint_name,
                "split": split,
                **record,
            }
        )
