"""The frozen v1 bots replay the first AlphaCat run's teachers exactly."""

import pytest

from carla.agents import V1_TEACHERS, make_agent
from carla.engine.config import EngineConfig
from carla.eval.behaviour import play_tracked
from carla.rl.strategy_imitation import archetype_of

# (winner, turns, final state hash) of these games played with the teachers at commit 3d841cf
REFERENCE = {
    ("heuristic_city_v1", 1): (0, 96, "5ec3cbf57113317f"),
    ("heuristic_city_v1", 2): (2, 74, "531d06986628e760"),
    ("heuristic_expansion_v1", 1): (0, 76, "6b39efbbcda42d96"),
    ("heuristic_expansion_v1", 2): (2, 66, "6ba5d5070b13cd3f"),
    ("heuristic_devcard_v1", 1): (1, 81, "6566488cbd0d2c10"),
    ("heuristic_devcard_v1", 2): (2, 98, "0f2d78e6cd6eab4f"),
}


@pytest.mark.parametrize(("name", "seed"), sorted(REFERENCE))
def test_v1_bots_reproduce_the_first_runs_teachers(name, seed):
    engine = EngineConfig(allow_domestic_trade=True, max_turns=500)
    agents = [make_agent(name), make_agent("heuristic"), make_agent(name), make_agent("random")]
    game, _ = play_tracked(agents, seed, engine)
    assert (game.winner, game.turn, game.state_hash()) == REFERENCE[(name, seed)]


def test_versioned_bots_keep_their_archetype():
    assert [archetype_of(t) for t in V1_TEACHERS] == ["city", "expansion", "devcard"]
    assert archetype_of("heuristic_contest") == "contest"


def test_v1_bots_play_under_the_no_repeat_rule():
    rules = EngineConfig(allow_domestic_trade=True, forbid_repeat_offers=True, max_turns=300)
    for name in V1_TEACHERS:
        agents = [make_agent(name), make_agent("heuristic"), make_agent(name), make_agent("random")]
        game, _ = play_tracked(agents, 4, rules)
        assert game.is_over
