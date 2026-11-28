"""Synchronous PPO with CSV journals, isolated validation and resumable collection."""

import logging
import time
from pathlib import Path

import numpy as np
import torch

from carla.agents import make_agent
from carla.config import save_config, to_dict
from carla.config.loader import from_dict
from carla.config.schema import ExperimentConfig
from carla.envs.catan_env import CatanEnv
from carla.models.factory import build_policy
from carla.rl.checkpoint import load_checkpoint, save_checkpoint
from carla.rl.evaluate import evaluate_policy
from carla.rl.metrics import (
    EPISODE_FIELDS,
    EVALUATION_FIELDS,
    UPDATE_FIELDS,
    EpisodeTracker,
    RolloutDiagnostics,
)
from carla.rl.opponents import League, bot_tables, is_league, validate_pool
from carla.rl.ppo import PPOLearner
from carla.rl.process_rollouts import SynchronousRolloutPool
from carla.rl.rollout import collect_rollouts, load_reference, reset_envs
from carla.rl.strategies import LIBRARY_KEY, StrategyAssigner, load_library
from carla.utils.logging import CsvJournal, write_json
from carla.utils.runs import (
    checkpoint_global_step,
    create_run_dir,
    record_session,
    run_lineage_start,
)
from carla.utils.seeding import derive_seed, seed_everything

log = logging.getLogger(__name__)


def _upgrade_trade_observation(obs: dict, card_limit: int | None) -> None:
    """Add actor-only fields to live observations from pre-decoder checkpoints."""
    if "own_hand_counts" not in obs:
        obs["own_hand_counts"] = np.rint(obs["hand"] * 10).astype(np.int64)
    if "trade_card_limit" not in obs:
        obs["trade_card_limit"] = np.asarray(
            [-1 if card_limit is None else card_limit], dtype=np.int64
        )


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def validate_strategy(config: ExperimentConfig) -> None:
    """Checks shared by `carla train`, `carla strategy-bc` and `carla league`."""
    model, strategy = config.model, config.strategy
    if model.encoder == "strategy" and not config.env.strategic_features:
        raise ValueError("model.encoder=strategy needs env.strategic_features=true")
    if model.encoder != "strategy" and (
        model.core != "none"
        or model.strategy_conditioning
        or model.strategy_selector
        or model.privileged_value
    ):
        raise ValueError("core, strategy conditioning and privileged values need encoder=strategy")
    if model.core_layers <= 0 or model.core_dim <= 0 or model.strategy_dim <= 0:
        raise ValueError("model.core_layers, core_dim and strategy_dim must be positive")
    if model.strategy_selector and not model.strategy_conditioning:
        raise ValueError("model.strategy_selector needs model.strategy_conditioning")
    if strategy.enabled and not model.strategy_conditioning:
        raise ValueError("strategy.enabled needs model.strategy_conditioning")
    if model.strategy_selector and model.num_strategies != len(strategy.archetypes):
        raise ValueError("model.num_strategies must equal len(strategy.archetypes)")
    if (
        strategy.enabled
        and strategy.selection in ("learned", "mixed")
        and not model.strategy_selector
    ):
        raise ValueError("learned strategy selection needs model.strategy_selector")
    for name in ("prescribed_prob", "none_prob", "pseudo_reward_prob", "sl_zero_prob"):
        if not 0 <= getattr(strategy, name) <= 1:
            raise ValueError(f"strategy.{name} must be a probability")
    if strategy.reconsider_turns <= 0:
        raise ValueError("strategy.reconsider_turns must be positive")
    if list(strategy.decay_turns) != sorted(strategy.decay_turns) or not strategy.decay_turns:
        raise ValueError("strategy.decay_turns must be a nonempty increasing list")
    if config.ppo.bptt == "sequence" and config.ppo.sequence_length <= 0:
        raise ValueError("ppo.sequence_length must be positive")
    if config.ppo.upgo_coef < 0 or config.ppo.strategy_value_coef < 0:
        raise ValueError("ppo.upgo_coef and strategy_value_coef cannot be negative")


def _validate(config: ExperimentConfig) -> None:
    if config.model.encoder not in ("mlp", "gnn", "strategy"):
        raise ValueError("model.encoder must be mlp, gnn or strategy")
    validate_strategy(config)
    if config.model.encoder == "mlp" and (
        config.model.belief != "none" or config.model.set_attention
    ):
        raise ValueError("belief and set attention require model.encoder=gnn")
    if config.model.encoder == "strategy" and config.model.set_attention:
        raise ValueError("model.set_attention is built into encoder=strategy; leave it false")
    if config.model.belief not in ("none", "gru"):
        raise ValueError("model.belief must be none or gru")
    if config.model.trade_decoder == "transformer":
        raise ValueError("transformer trade decoding is not implemented")
    if config.model.max_trade_cards_per_side < 1:
        raise ValueError("model.max_trade_cards_per_side must be positive")
    if config.runtime.num_workers <= 0 or config.runtime.envs_per_worker <= 0:
        raise ValueError("synchronous PPO requires positive workers and environments per worker")
    validate_pool(config.opponents)
    if config.ppo.total_env_steps <= 0 or config.ppo.rollout_steps <= 0:
        raise ValueError("PPO step budgets must be positive")
    if config.ppo.epochs <= 0 or config.ppo.minibatch_size <= 0:
        raise ValueError("PPO epochs and minibatch size must be positive")
    if config.runtime.checkpoint_every <= 0 or config.runtime.log_every <= 0:
        raise ValueError("checkpoint and log intervals must be positive")
    if config.runtime.torch_threads_per_worker <= 0:
        raise ValueError("torch_threads_per_worker must be positive")
    if not 0 <= config.ppo.gae_lambda <= 1 or not 0 <= config.ppo.gamma <= 1:
        raise ValueError("gamma and gae_lambda must be between zero and one")
    if config.ppo.micro_batch_size is not None and config.ppo.micro_batch_size <= 0:
        raise ValueError("ppo.micro_batch_size must be positive")
    if config.ppo.reference_kl_coef < 0:
        raise ValueError("ppo.reference_kl_coef cannot be negative")
    if config.ppo.reference_kl_coef > 0 and config.ppo.reference_checkpoint is None:
        raise ValueError("ppo.reference_kl_coef needs ppo.reference_checkpoint")
    if config.env.shaping != "none" and config.env.shaping_gamma != config.ppo.gamma:
        raise ValueError("env.shaping_gamma must equal ppo.gamma for potential-based shaping")
    if config.eval.every_env_steps < 0 or config.eval.boards <= 0:
        raise ValueError("evaluation interval must be nonnegative and boards positive")
    from carla.agents.registry import is_agent_name

    if (
        not config.eval.opponents
        or any(
            not all(is_agent_name(part.strip()) for part in name.split(","))
            for name in config.eval.opponents
        )
        or len(set(config.eval.opponents)) != len(config.eval.opponents)
    ):
        raise ValueError(
            "evaluation opponents must be distinct registry agent names or tables of three"
        )


def _load_initial_weights(path: Path, policy, config: ExperimentConfig) -> int | None:
    """Copy policy weights from another run's checkpoint into a fresh run.

    Only the network is reused: the optimizer, counters, environments and journals start anew,
    so the opponents, reward or PPO settings may differ (e.g. a curriculum stage). The model
    architecture must match exactly.
    """
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("config") is None:
        raise ValueError(f"init checkpoint has no experiment config: {path}")
    saved = to_dict(from_dict(ExperimentConfig, data["config"]))["model"]
    if saved != to_dict(config)["model"]:
        changed = sorted(k for k in saved if saved[k] != to_dict(config)["model"].get(k))
        raise ValueError(f"init checkpoint model config differs: {', '.join(changed)}")
    policy.load_state_dict(data["policy"])
    return checkpoint_global_step(path, data)


def train(
    config: ExperimentConfig,
    resume: Path | None = None,
    *,
    run_dir: Path | None = None,
    init_from: Path | None = None,
) -> Path:
    """Train from scratch, resume a run (`resume`), or start a new run from another run's
    policy weights (`init_from`)."""
    if resume is not None and init_from is not None:
        raise ValueError("use either resume or init_from, not both")
    _validate(config)
    seed_everything(config.seed, config.runtime.deterministic_torch)
    torch.set_num_threads(config.runtime.torch_threads_per_worker)
    if resume is not None:
        resume = Path(resume).resolve()
        # Retained checkpoints live one directory below the run root.
        run_dir = resume.parent.parent if resume.parent.name == "checkpoints" else resume.parent
    elif run_dir is None:
        run_dir = create_run_dir(config)
    run_dir = Path(run_dir).resolve()
    device = resolve_device(config.runtime.device)
    policy = build_policy(config.model)
    learner = PPOLearner(
        policy,
        config.ppo,
        str(device),
        strategy_coef=config.strategy.pseudo_reward_coef if config.strategy.enabled else 0.0,
        selector_entropy_coef=config.strategy.selector_entropy_coef,
        strategy_share=config.strategy.advantage_share if config.strategy.enabled else None,
    )
    library = load_library(config, init_from or resume)
    strategies = (
        StrategyAssigner(
            config.strategy, library, derive_seed(config.seed, "worker", 0, "strategy")
        )
        if config.strategy.enabled and config.runtime.num_workers == 1
        else None
    )
    extra = {LIBRARY_KEY: library.to_arrays()} if library is not None else None
    # Worker processes load their own reference; only in-process collection needs this one.
    reference = load_reference(config.ppo, device) if config.runtime.num_workers == 1 else None
    league = (
        League(
            config.opponents,
            config.engine,
            config.env,
            derive_seed(config.seed, "worker", 0, "league"),
            device,
        )
        if config.runtime.num_workers == 1 and is_league(config.opponents)
        else None
    )
    if config.runtime.num_workers > 1:
        envs = []
    elif league is not None:
        envs = [
            CatanEnv(config.engine, config.env, league.sample())
            for _ in range(config.runtime.envs_per_worker)
        ]
    else:
        envs = [
            CatanEnv(config.engine, config.env, [make_agent(kind) for kind in table])
            for table in bot_tables(config.opponents, 1, config.runtime.envs_per_worker)[0]
        ]
    observations = None
    env_steps = 0
    state = {}
    saved_workers = None
    if resume is not None:
        meta = load_checkpoint(resume, policy, learner.optimizer, restore_rng=True)
        saved = to_dict(from_dict(ExperimentConfig, meta["config"]))
        current = to_dict(config)
        if saved["seed"] != current["seed"]:
            raise ValueError("resume config mismatch: seed")
        for section in ("engine", "env", "model", "opponents", "eval"):
            if saved[section] != current[section]:
                raise ValueError(f"resume config mismatch: {section}")
        for key in current["ppo"]:
            # Neither the step budget nor gradient accumulation changes what a run learns.
            if key in ("total_env_steps", "micro_batch_size"):
                continue
            if saved["ppo"][key] != current["ppo"][key]:
                raise ValueError(f"resume config mismatch: ppo.{key}")
        if saved["runtime"]["num_workers"] != current["runtime"]["num_workers"]:
            raise ValueError("resume config mismatch: runtime.num_workers")
        state = meta["training_state"]
        if state is None:
            raise ValueError("checkpoint has no environment state; cannot resume this training run")
        if config.runtime.num_workers > 1:
            saved_workers = state.get("worker_states")
            if saved_workers is None or len(saved_workers) != config.runtime.num_workers:
                raise ValueError("resume worker count does not match runtime.num_workers")
            for worker in saved_workers:
                for obs in worker["observations"] or []:
                    _upgrade_trade_observation(obs, config.engine.max_trade_cards_per_side)
        elif "envs" in state:
            envs, observations = state["envs"], state["observations"]
            if league is not None and state.get("league") is not None:
                league.restore(state["league"])
            if strategies is not None and state.get("strategies") is not None:
                strategies.restore(state["strategies"])
        elif config.runtime.envs_per_worker == 1:
            envs, observations = [state["env"]], [state["obs"]]
        else:
            raise ValueError(
                "single-environment checkpoint cannot resume with multiple environments"
            )
        if config.runtime.num_workers == 1 and (
            len(envs) != config.runtime.envs_per_worker or len(observations) != len(envs)
        ):
            raise ValueError("resume environment count does not match runtime.envs_per_worker")
        if observations is not None:
            for obs in observations:
                _upgrade_trade_observation(obs, config.engine.max_trade_cards_per_side)
        env_steps = int(meta["counters"]["env_steps"])
        learner.version = int(meta["counters"]["updates"])
        if config.ppo.total_env_steps < env_steps:
            raise ValueError("total_env_steps cannot be smaller than the restored decision count")
    lineage_start = (
        state.get("lineage_start_env_steps", run_lineage_start(run_dir))
        if resume is not None
        else 0
    )
    if init_from is not None:
        init_from = Path(init_from).resolve()
        lineage_start = _load_initial_weights(init_from, policy, config)
    if resume is None and config.runtime.num_workers == 1:
        seeds = [
            (
                derive_seed(config.seed, "worker", 0)
                if i == 0
                else derive_seed(config.seed, "worker", 0, "env", i)
            )
            for i in range(len(envs))
        ]
        if league is not None or strategies is not None:
            observations = reset_envs(envs, policy, league, seeds, strategies)
        else:
            observations = [env.reset(seed=seed)[0] for env, seed in zip(envs, seeds, strict=True)]

    trackers = state.get("trackers", [EpisodeTracker(partial=resume is not None) for _ in envs])
    committed = state.get("log_rows", {})
    journals = {
        name: CsvJournal(run_dir / f"{name}.csv", fields, committed.get(name, 0))
        for name, fields in (
            ("updates", UPDATE_FIELDS),
            ("episodes", EPISODE_FIELDS),
            ("evaluation_games", EVALUATION_FIELDS),
        )
    }
    save_config(config, run_dir / "config.yaml")
    metadata = record_session(
        run_dir,
        str(device),
        resume=resume,
        init_from=init_from,
        lineage_start_env_steps=lineage_start,
    )
    training_seconds = state.get("training_seconds", 0.0)
    evaluation_seconds = state.get("evaluation_seconds", 0.0)
    previous_wall = state.get("wall_seconds", 0.0)
    started = time.perf_counter()
    optimizer_steps_total = state.get("optimizer_steps_total", 0)
    last_evaluation = state.get("last_evaluation", -1)
    interval = config.eval.every_env_steps
    next_evaluation = ((env_steps // interval) + 1) * interval if interval else 0
    pool = None
    file_log = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    file_log.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    previous_log_level = log.level
    log.setLevel(logging.INFO)
    log.addHandler(file_log)

    def wall_seconds() -> float:
        return previous_wall + time.perf_counter() - started

    def checkpoint(path: Path) -> None:
        save_checkpoint(
            path,
            policy,
            optimizer=learner.optimizer,
            config=config,
            training_state={
                "envs": envs,
                "observations": observations,
                "trackers": trackers,
                "worker_states": pool.snapshot() if pool is not None else None,
                "league": None if league is None else league.state(),
                "strategies": None if strategies is None else strategies.state(),
                "log_rows": {k: v.rows for k, v in journals.items()},
                "training_seconds": training_seconds,
                "evaluation_seconds": evaluation_seconds,
                "wall_seconds": wall_seconds(),
                "optimizer_steps_total": optimizer_steps_total,
                "last_evaluation": last_evaluation,
                "lineage_start_env_steps": lineage_start,
            },
            env_steps=env_steps,
            updates=learner.version,
            extra=extra,
        )

    def evaluate(target: int) -> None:
        nonlocal evaluation_seconds, last_evaluation
        checkpoint_name = (
            f"checkpoints/step_{env_steps:012d}.pt" if config.eval.retain_checkpoints else ""
        )
        start = time.perf_counter()
        records = []
        for opponent in config.eval.opponents:
            result = evaluate_policy(
                policy,
                config,
                opponent=opponent,
                boards=config.eval.boards,
                seed=config.eval.seed,
                deterministic=config.eval.deterministic,
                library=library,
            )
            records.extend(result.records)
            log.info(
                "validation vs %s at %d decisions: %d/%d wins (%.3f)",
                opponent,
                env_steps,
                result.wins,
                result.games,
                result.win_rate,
            )
        evaluation_seconds += time.perf_counter() - start
        for record in records:
            journals["evaluation_games"].write(
                {
                    "update": learner.version,
                    "env_steps": env_steps,
                    "evaluation_target": target,
                    "training_seconds": training_seconds,
                    "wall_seconds": wall_seconds(),
                    "checkpoint": checkpoint_name,
                    "split": "validation",
                    **record,
                }
            )
        last_evaluation = env_steps
        if config.eval.retain_checkpoints:
            checkpoint(run_dir / checkpoint_name)

    try:
        log.info("run directory %s (learner device %s)", run_dir, device)
        if resume is not None:
            log.info("resumed update %d at %d learner decisions", learner.version, env_steps)
        if init_from is not None:
            log.info("initialized policy weights from %s", init_from)
        if config.runtime.num_workers > 1:
            pool = SynchronousRolloutPool(config, saved_workers, library)
        # An untrained evaluation makes the starting performance visible on every curve.
        if interval and last_evaluation < 0:
            evaluate(env_steps)
            checkpoint(run_dir / "latest.pt")
        while env_steps < config.ppo.total_env_steps:
            remaining = config.ppo.total_env_steps - env_steps
            active = min(config.runtime.num_workers * config.runtime.envs_per_worker, remaining)
            steps = min(config.ppo.rollout_steps, remaining // active)
            records = []
            diagnostics = RolloutDiagnostics()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            if pool is not None:
                batches, records, diagnostics = pool.collect(
                    policy, learner.version, steps, active, env_steps
                )
            else:
                if league is not None:
                    league.add_snapshot(policy, learner.version)
                batches, next_observations = collect_rollouts(
                    envs[:active],
                    policy,
                    steps,
                    observations=observations[:active],
                    policy_version=learner.version,
                    trackers=trackers[:active],
                    episode_records=records,
                    diagnostics=diagnostics,
                    env_steps=env_steps,
                    reference=reference,
                    league=league,
                    strategies=strategies,
                    reference_heads=config.ppo.reference_kl_heads,
                )
                observations[:active] = next_observations
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            collection_seconds = time.perf_counter() - start
            start = time.perf_counter()
            learner.progress = env_steps
            stats = learner.update(batches)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            update_seconds = time.perf_counter() - start
            training_seconds += collection_seconds + update_seconds
            samples = sum(map(len, batches))
            env_steps += samples
            optimizer_steps_total += int(stats["optimizer_steps"])
            for record in records:
                journals["episodes"].write({"update": learner.version, **record})
            journals["updates"].write(
                {
                    "update": learner.version,
                    "env_steps": env_steps,
                    "samples": samples,
                    "optimizer_steps_total": optimizer_steps_total,
                    "episodes_completed": len(records),
                    "terminal_outcomes": sum(r["outcome"] != "truncated" for r in records),
                    "truncations": sum(r["outcome"] == "truncated" for r in records),
                    "nonzero_rewards": sum(int((b.rewards != 0).sum()) for b in batches),
                    "collection_seconds": collection_seconds,
                    "update_seconds": update_seconds,
                    "training_seconds": training_seconds,
                    "evaluation_seconds": evaluation_seconds,
                    "wall_seconds": wall_seconds(),
                    "decisions_per_second": samples / (collection_seconds + update_seconds),
                    **stats,
                    **diagnostics.result(),
                }
            )
            if (
                learner.version % config.runtime.log_every == 0
                or env_steps == config.ppo.total_env_steps
            ):
                log.info(
                    "update %d | decisions %d/%d | episodes %d | policy %.4f | value %.4f | entropy %.3f | KL %.4f",
                    learner.version,
                    env_steps,
                    config.ppo.total_env_steps,
                    len(records),
                    stats["policy_loss"],
                    stats["value_loss"],
                    stats["entropy"],
                    stats["approx_kl"],
                )
            if interval and (
                env_steps >= next_evaluation or env_steps == config.ppo.total_env_steps
            ):
                evaluate(next_evaluation if env_steps >= next_evaluation else env_steps)
                next_evaluation = ((env_steps // interval) + 1) * interval
            if (
                learner.version % config.runtime.checkpoint_every == 0
                or env_steps == config.ppo.total_env_steps
            ):
                checkpoint(run_dir / "latest.pt")
        if interval and last_evaluation != env_steps:
            evaluate(env_steps)
            checkpoint(run_dir / "latest.pt")
        metadata["status"] = "complete"
        metadata["env_steps"] = env_steps
        write_json(run_dir / "metadata.json", metadata)
    finally:
        if pool is not None:
            pool.close()
        for env in envs:
            env.close()
        log.removeHandler(file_log)
        log.setLevel(previous_log_level)
        file_log.close()
    return run_dir
