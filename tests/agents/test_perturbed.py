"""Perturbed styled bots (`<bot>~<scale>`): seeded style draws and registry names."""

import random

import pytest

from carla.agents import AGENTS, is_agent_name, make_agent
from carla.agents.registry import split_perturbation
from carla.agents.strategic import STYLES, perturb_style
from carla.engine.config import EngineConfig
from carla.engine.game import Game


def test_every_style_is_a_registered_bot():
    for style in STYLES:
        agent = make_agent(f"heuristic_{style}")
        assert agent.style == STYLES[style] and agent.name == f"heuristic_{style}"
    assert {f"heuristic_{s}" for s in STYLES} <= set(AGENTS)


def test_perturbed_styles_are_seeded_and_stay_in_range():
    base = STYLES["city"]
    assert perturb_style(base, 0.0, random.Random(1)) is base
    a = perturb_style(base, 0.3, random.Random(1))
    assert a == perturb_style(base, 0.3, random.Random(1))
    assert a != perturb_style(base, 0.3, random.Random(2))
    assert a.longest_road == base.longest_road and set(a.goal_values) == set(base.goal_values)
    assert all(w > 0 for w in a.resource_weights) and all(v > 0 for v in a.goal_values.values())
    for _ in range(50):
        s = perturb_style(base, 1.0, random.Random(_))
        assert 0 <= s.contest <= 1 and 0 <= s.caution <= 1 and 0 <= s.knight_eagerness <= 1


def test_registry_names_of_perturbed_bots():
    assert split_perturbation("heuristic_city") == ("heuristic_city", 0.0)
    assert split_perturbation("heuristic_city~0.25") == ("heuristic_city", 0.25)
    assert is_agent_name("heuristic_contest~0.2")
    for bad in (
        "heuristic~0.2",  # the baseline bot has no style parameters
        "heuristic_city_v1~0.2",  # the frozen bots stay frozen
        "jsettlers-fast-native~0.2",
        "heuristic_city~0",
        "heuristic_city~2",
        "heuristic_city~x",
        "heuristic_nothing~0.2",
    ):
        assert not is_agent_name(bad), bad
    with pytest.raises(ValueError, match="no style parameters"):
        make_agent("heuristic~0.2")


def test_a_perturbed_bot_draws_a_new_style_each_game_and_replays_exactly():
    agent = make_agent("heuristic_expansion~0.2")
    assert agent.name == "heuristic_expansion~0.2" and agent.perturbation == 0.2
    game = Game(EngineConfig(), seed=1)
    agent.reset(game, 0, seed=11)
    first = agent.style
    agent.reset(game, 0, seed=12)
    assert agent.style != first and agent.style.name == "expansion~0.2"
    agent.reset(game, 0, seed=11)
    assert agent.style == first
    assert make_agent("heuristic_expansion").style == STYLES["expansion"]


def _play(names, seed):
    game = Game(EngineConfig(max_turns=120), seed=seed)
    agents = [make_agent(n) for n in names]
    for seat, agent in enumerate(agents):
        agent.reset(game, seat, 1000 + seat)
    while not game.is_over:
        seat = game.decision_player
        game.step(agents[seat].act(game, seat, game.legal_actions()))
    return [step.action for step in game.history]


def test_games_of_perturbed_bots_are_reproducible():
    names = ["heuristic_city~0.2", "heuristic_devcard~0.2", "heuristic_contest~0.2", "heuristic"]
    assert _play(names, 5) == _play(names, 5)
