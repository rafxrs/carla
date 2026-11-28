"""Strategy-styled heuristic teachers: legal, deterministic, competent and distinct."""

import pytest

from carla.agents import TEACHERS, make_agent
from carla.agents.strategic import GOAL_COSTS, StrategicHeuristic
from carla.engine import actions as A
from carla.engine.config import EngineConfig
from carla.eval.behaviour import behaviour_profile, play_tracked
from tests.engine.scenario import give, post_setup_game


@pytest.mark.parametrize("name", TEACHERS)
def test_teachers_play_legal_deterministic_games_with_domestic_trade(name):
    engine = EngineConfig(allow_domestic_trade=True)
    results = []
    for _ in range(2):
        agents = [make_agent(name), make_agent("heuristic"), make_agent(name), make_agent("random")]
        game, _ = play_tracked(agents, seed=5, engine=engine)
        results.append((game.winner, game.turn, game.state_hash()))
    assert results[0] == results[1]


def test_teacher_styles_are_distinct_and_beat_random_bots():
    rows = {
        r["agent"]: r
        for r in behaviour_profile(
            [lambda n=n: make_agent(n) for n in (*TEACHERS, "random")], games=3, seed=1
        )
    }
    city, expansion, devcard = (rows[n] for n in TEACHERS)
    assert city["mean_cities"] > expansion["mean_cities"]
    assert expansion["mean_roads"] > city["mean_roads"]
    assert expansion["mean_settlements"] > city["mean_settlements"]
    assert devcard["mean_dev_bought"] > max(city["mean_dev_bought"], expansion["mean_dev_bought"])
    assert devcard["mean_knights"] > city["mean_knights"]
    assert rows["random"]["win_rate"] < min(r["win_rate"] for r in (city, expansion, devcard))


def test_reserved_cards_are_kept_when_discarding_and_buying():
    game = post_setup_game()
    agent = StrategicHeuristic("city")
    agent.reset(game, 0, 0)
    agent.goal = "city"
    give(game, 0, (0, 0, 4, 2, 2))
    s = game.state
    assert agent.reserved(s, 0) == [0, 0, 0, 2, 2]
    # A development card costs wool, grain and ore: it would eat into the city's grain and ore.
    assert not agent._keeps_reserve(s, 0, GOAL_COSTS["dev"])
    discards = [A.DISCARD_OF[r] for r in range(5) if s.hands[0][r]]
    assert agent._discard(s, 0, discards).resource == 2  # wool: the only surplus


def test_plan_keeps_its_goal_unless_clearly_beaten():
    game = post_setup_game()
    agent = StrategicHeuristic("expansion")
    agent.reset(game, 0, 0)
    first = agent.plan(game.state, 0)
    assert agent.plan(game.state, 0) == first
    assert agent.goal_changes == 1


def _counter_setup(proposer_vp: int = 0):
    from carla.engine.actions import Action, ActionType, TradeOffer

    rules = EngineConfig(allow_domestic_trade=True, forbid_repeat_offers=True)
    game = post_setup_game(config=rules)
    give(game, 0, (0, 0, 3, 0, 0))
    give(game, 1, (0, 2, 0, 1, 0))  # city goal: needs 1 grain, 3 ore; brick is surplus
    if proposer_vp:
        from tests.engine.scenario import put_settlement

        for corner in (0, 10, 20, 30):
            put_settlement(game, 0, corner, city=True)
        assert game.victory_points(0) >= proposer_vp
    wool_for_brick = Action(
        ActionType.PROPOSE_TRADE, trade=TradeOffer((0, 0, 1, 0, 0), (0, 1, 0, 0, 0))
    )
    game.step(wool_for_brick)
    bot = StrategicHeuristic("city")
    bot.goal = "city"
    return game, bot


def test_counteroffer_gives_what_the_proposer_wants_for_two_needed_cards():
    game, bot = _counter_setup()
    assert game.state.decision_player == 1
    action = bot.act(game, 1, game.legal_actions())
    assert action.type == A.ActionType.PROPOSE_TRADE
    # the proposer asked for brick (surplus here): give one brick, ask two ore (the goal's need)
    assert action.trade.give == (0, 1, 0, 0, 0) and action.trade.receive == (0, 0, 0, 0, 2)
    assert game.is_legal(action)


def test_no_counteroffer_to_a_seat_close_to_winning():
    game, bot = _counter_setup(proposer_vp=8)
    assert game.state.decision_player == 1
    assert bot.act(game, 1, game.legal_actions()) == A.REJECT_TRADE


def test_second_offer_uses_revealed_demand_and_never_repeats():
    from carla.engine.state import Phase

    rules = EngineConfig(allow_domestic_trade=True, forbid_repeat_offers=True)
    game = post_setup_game(config=rules)
    give(game, 0, (0, 2, 3, 1, 0))  # seat 0: city goal needs 1 grain and 3 ore
    give(game, 1, (0, 0, 0, 0, 2))
    bot = StrategicHeuristic("city")
    bot.goal = "city"
    bot.plan = lambda s, seat: "city"
    first = bot.act(game, 0, game.legal_actions())
    assert first.type == A.ActionType.PROPOSE_TRADE
    game.step(first)
    assert first.trade.give == (0, 0, 2, 0, 0) and first.trade.receive == (0, 0, 0, 1, 0)
    # seat 1 counters: it shows ore and asks for wool
    from carla.engine.actions import Action, ActionType, TradeOffer

    game.step(Action(ActionType.PROPOSE_TRADE, trade=TradeOffer((0, 0, 0, 0, 1), (0, 0, 1, 0, 0))))
    while game.state.phase == Phase.TRADE_RESPONSE:
        game.step(A.REJECT_TRADE)
    game.step(A.CANCEL_TRADE)
    second = bot.act(game, 0, game.legal_actions())
    # wool is what seat 1 wants: one wool, priced at two ore (which seat 1 showed it holds)
    assert second.trade.give == (0, 0, 1, 0, 0) and second.trade.receive == (0, 0, 0, 0, 2)
    assert game.is_legal(second)
    game.step(second)
    while game.state.phase == Phase.TRADE_RESPONSE:
        game.step(A.REJECT_TRADE)
    game.step(A.CANCEL_TRADE)
    third = bot.act(game, 0, game.legal_actions())
    assert third.type != A.ActionType.PROPOSE_TRADE  # at most max_offers offers a turn


def test_rejects_trades_no_better_than_the_bank():
    from carla.engine.actions import Action, ActionType, TradeOffer

    game = post_setup_game(config=EngineConfig(allow_domestic_trade=True))
    give(game, 0, (0, 0, 0, 0, 1))
    give(game, 1, (0, 5, 0, 1, 0))  # city goal: brick is surplus, ore is needed
    bot = StrategicHeuristic("city")
    bot.goal = "city"
    # one ore for four brick: closer to the city, but the bank charges no more
    game.step(Action(ActionType.PROPOSE_TRADE, trade=TradeOffer((0, 0, 0, 0, 1), (0, 4, 0, 0, 0))))
    assert bot.act(game, 1, game.legal_actions()) != A.ACCEPT_TRADE
    game2 = post_setup_game(config=EngineConfig(allow_domestic_trade=True))
    give(game2, 0, (0, 0, 0, 0, 1))
    give(game2, 1, (0, 5, 0, 1, 0))
    # one ore for two brick is cheaper than the bank: accepted
    game2.step(Action(ActionType.PROPOSE_TRADE, trade=TradeOffer((0, 0, 0, 0, 1), (0, 2, 0, 0, 0))))
    assert bot.act(game2, 1, game2.legal_actions()) == A.ACCEPT_TRADE


def test_confirm_skips_counteroffers_that_take_reserved_cards():
    from carla.engine.actions import Action, ActionType, TradeOffer
    from carla.engine.state import Phase

    game = post_setup_game(config=EngineConfig(allow_domestic_trade=True))
    give(game, 0, (0, 2, 0, 2, 2))  # seat 0, city goal: holds 2 grain (reserved), needs ore
    give(game, 1, (0, 0, 0, 0, 3))
    bot = StrategicHeuristic("city")
    bot.goal = "city"
    game.step(Action(ActionType.PROPOSE_TRADE, trade=TradeOffer((0, 1, 0, 0, 0), (0, 0, 0, 0, 1))))
    # seat 1 counters: one ore for a grain the city needs
    game.step(Action(ActionType.PROPOSE_TRADE, trade=TradeOffer((0, 0, 0, 0, 1), (0, 0, 0, 1, 0))))
    while game.state.phase == Phase.TRADE_RESPONSE:
        game.step(A.REJECT_TRADE)
    assert bot.act(game, 0, game.legal_actions()) == A.CANCEL_TRADE
