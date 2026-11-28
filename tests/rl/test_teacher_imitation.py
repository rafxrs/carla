"""Behaviour cloning from weighted teacher pools (`imitation.*`) and the teacher league config."""

from collections import Counter
from dataclasses import replace

import pytest
import torch

from carla.config import load_config
from carla.config.schema import WeightedAgent
from carla.rl.opponents import agent_name, validate_pool
from carla.rl.strategy_imitation import (
    allocate,
    archetype_of,
    collect_strategy_demonstrations,
    strategy_behaviour_clone,
    table_pool,
    teacher_pool,
    validate_imitation,
)
from carla.rl.train import _validate, train

SMOKE = "configs/teacher_league_smoke.yaml"


def smoke(tmp_path, **imitation):
    cfg = load_config(SMOKE)
    return replace(
        cfg,
        engine=replace(cfg.engine, max_turns=6),
        imitation=replace(cfg.imitation, **imitation),
        ppo=replace(cfg.ppo, reference_checkpoint=None, reference_kl_coef=0.0),
        runtime=replace(cfg.runtime, output_dir=str(tmp_path), checkpoint_every=1),
    )


def test_allocation_follows_the_weights_and_keeps_the_round_robin():
    equal = tuple(WeightedAgent(n) for n in ("a", "b", "c"))
    assert allocate(equal, 7) == ["a", "b", "c", "a", "b", "c", "a"]
    pool = (WeightedAgent("a", 3.0), WeightedAgent("b", 1.0))
    names = allocate(pool, 40)
    assert Counter(names) == {"a": 30, "b": 10}
    assert Counter(names[:8]) == {"a": 6, "b": 2}  # every prefix holds about the same mix


def test_default_pools_are_the_strategy_teachers():
    cfg = load_config("configs/experiments/alphacat.yaml")
    assert [a.name for a in teacher_pool(cfg)] == list(cfg.strategy.teachers)
    assert [a.name for a in table_pool(cfg)] == [*cfg.strategy.teachers, "heuristic"]
    assert archetype_of("heuristic_city~0.2") == "city"
    assert archetype_of("heuristic_devcard_v1") == "devcard"


@pytest.mark.parametrize(
    ("pool", "message"),
    [
        ((WeightedAgent("heuristic_city", 0.0),), "positive weight"),
        ((WeightedAgent("no_such_bot"),), "unknown agent"),
        ((WeightedAgent("jsettlers-fast-adapted"),), "another process"),
    ],
)
def test_bad_teacher_pools_are_refused(pool, message):
    cfg = load_config(SMOKE)
    with pytest.raises(ValueError, match=message):
        validate_imitation(replace(cfg, imitation=replace(cfg.imitation, teachers=pool)))


def test_teacher_league_configs_validate():
    for path in ("configs/experiments/teacher_league.yaml", SMOKE):
        cfg = load_config(path)
        _validate(cfg)
        validate_imitation(cfg)
        validate_pool(cfg.opponents)
        assert not cfg.strategy.enabled and not cfg.model.strategy_selector
        names = {agent_name(s) for s in cfg.opponents.pool if s.kind not in ("self", "snapshot")}
        assert "jsettlers-fast-native" in names
        assert any("~" in a.name for a in cfg.imitation.teachers)


def test_demonstrations_without_strategies_make_no_library(tmp_path):
    from carla.models import build_policy

    cfg = smoke(tmp_path)
    data, library = collect_strategy_demonstrations(cfg, build_policy(cfg.model), 4)
    assert library is None
    assert data["teachers"] == [a.name for a in cfg.imitation.teachers]
    assert len(data["lengths"]) == 4 and data["lengths"].min() > 0


def test_teacher_clone_trains_against_the_teacher_league(tmp_path):
    cfg = smoke(tmp_path)
    bc = strategy_behaviour_clone(cfg, tmp_path / "bc", games=4, epochs=1, eval_boards=0)
    assert "strategy_library" not in torch.load(bc, weights_only=False)
    cfg = replace(
        cfg,
        ppo=replace(
            cfg.ppo, total_env_steps=128, reference_checkpoint=str(bc), reference_kl_coef=0.1
        ),
    )
    run = train(cfg, init_from=bc)
    assert torch.load(run / "latest.pt", weights_only=False)["counters"]["env_steps"] == 128
