"""`forbid_repeat_offers`: a seat may not propose the same terms twice in one turn."""

import pytest

from carla.engine import actions as A
from carla.engine.actions import Action, ActionType, TradeOffer
from carla.engine.config import EngineConfig
from carla.engine.game import Game, IllegalActionError
from carla.engine.record import GameRecord
from carla.engine.simulate import play_random_game
from carla.engine.state import GameState, Phase
from tests.engine.scenario import check_invariants, give, post_setup_game

RULES = EngineConfig(allow_domestic_trade=True, forbid_repeat_offers=True)


def offer(give_: tuple[int, ...], receive: tuple[int, ...]) -> Action:
    return Action(ActionType.PROPOSE_TRADE, trade=TradeOffer(give_, receive))


def everyone_rejects(game: Game) -> None:
    while game.state.phase == Phase.TRADE_RESPONSE:
        game.step(A.REJECT_TRADE)
    game.step(A.CANCEL_TRADE)


def trade_game(config: EngineConfig = RULES) -> Game:
    game = post_setup_game(config=config)
    give(game, 0, (3, 0, 0, 0, 0))
    give(game, 1, (0, 2, 1, 0, 0))
    return game


def test_needs_a_proposal_cap():
    with pytest.raises(ValueError, match="max_trade_proposals_per_turn"):
        EngineConfig(
            allow_domestic_trade=True, forbid_repeat_offers=True, max_trade_proposals_per_turn=None
        )


def test_repeated_offer_is_illegal_within_the_turn_only():
    game = trade_game()
    first = offer((1, 0, 0, 0, 0), (0, 1, 0, 0, 0))
    multi = offer((2, 0, 0, 0, 0), (0, 1, 0, 0, 0))
    game.step(first)
    everyone_rejects(game)
    assert first not in game.legal_actions() and not game.is_legal(first)
    with pytest.raises(IllegalActionError):
        game.step(first)
    assert game.is_legal(offer((1, 0, 0, 0, 0), (0, 0, 1, 0, 0)))  # other terms stay legal
    game.step(multi)
    everyone_rejects(game)
    assert not game.is_legal(multi)
    check_invariants(game)
    # the next turn starts with a clean slate
    game.step(A.END_TURN)
    assert game.state.offers_made == [[], [], [], []]


def test_counteroffers_count_as_offers_of_the_responder():
    game = trade_game()
    counter = offer((0, 1, 0, 0, 0), (1, 0, 0, 0, 0))
    game.step(offer((1, 0, 0, 0, 0), (0, 0, 1, 0, 0)))
    assert game.state.decision_player == 1 and counter in game.legal_actions()
    game.step(counter)
    while game.state.phase == Phase.TRADE_RESPONSE:
        game.step(A.REJECT_TRADE)
    game.step(A.CANCEL_TRADE)
    game.step(offer((1, 0, 0, 0, 0), (0, 1, 0, 0, 0)))
    assert game.state.decision_player == 1
    assert counter not in game.legal_actions() and not game.is_legal(counter)


def test_default_rules_allow_repeats_and_serialize_as_before():
    config = EngineConfig(allow_domestic_trade=True)
    assert "forbid_repeat_offers" not in config.to_dict()
    game = trade_game(config)
    first = offer((1, 0, 0, 0, 0), (0, 1, 0, 0, 0))
    game.step(first)
    everyone_rejects(game)
    assert first in game.legal_actions()
    assert "offers_made" not in game.state.to_dict()


def test_state_round_trip_and_replay_under_the_rule():
    game = trade_game()
    game.step(offer((1, 0, 0, 0, 0), (0, 1, 0, 0, 0)))
    data = game.state.to_dict()
    assert data["offers_made"][0] == [[[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]]]
    restored = GameState.from_dict(data)
    assert restored.offers_made == game.state.offers_made
    copy = game.state.copy()
    copy.offers_made[0].append(TradeOffer((0,) * 5, (0,) * 5))
    assert len(game.state.offers_made[0]) == 1  # copies do not share the lists

    played = play_random_game(seed=3, config=RULES)
    record = GameRecord.from_game(played)
    assert record.replay().state_hash() == played.state_hash()
    assert EngineConfig.from_dict(RULES.to_dict()) == RULES


@pytest.mark.parametrize("name", ["random", "heuristic", "heuristic_city", "heuristic_devcard"])
def test_bots_play_whole_games_under_the_rule(name):
    from carla.agents import make_agent
    from carla.eval.behaviour import play_tracked

    for seed in range(3):
        agents = [make_agent(name), make_agent("heuristic"), make_agent("random"), make_agent(name)]
        game, _ = play_tracked(agents, seed, RULES)
        assert game.is_over
        made = [
            st.action.trade for st in game.history if st.action.type == ActionType.PROPOSE_TRADE
        ]
        assert made  # they do trade
