"""Road planning, racing for contested sites, and valued trades of the styled bots."""

import copy
import random

import pytest

from carla.agents import STYLED_BOTS, make_agent
from carla.agents.strategic import LOST_RACE, STYLES, StrategicHeuristic, road_distances
from carla.engine import actions as A
from carla.engine.actions import Action, ActionType, TradeOffer
from carla.engine.config import EngineConfig
from carla.engine.constants import DESERT, NUM_PLAYERS, NUM_RESOURCES
from carla.engine.game import Game
from carla.engine.rules import distance_rule_ok, longest_road_length, road_edges
from carla.engine.state import Phase
from carla.engine.topology import CORNER_LINKS, CORNER_TILES, NUM_CORNERS
from carla.eval.behaviour import play_tracked
from tests.engine.scenario import BOARD, give, post_setup_game, put_road, put_settlement

RULES = EngineConfig(allow_domestic_trade=True, forbid_repeat_offers=True, max_turns=400)


def _path(start: int, length: int) -> list[tuple[int, int]]:
    """A simple path of `length` (edge, corner) steps from `start` (deterministic)."""
    path, seen, corner = [], {start}, start
    for _ in range(length):
        edge, corner = next((e, c) for e, c in CORNER_LINKS[corner] if c not in seen)
        seen.add(corner)
        path.append((edge, corner))
    return path


def test_road_distances_follow_free_edges_and_stop_at_rival_buildings():
    game = post_setup_game()
    put_settlement(game, 0, 0)
    (e1, c1), _ = _path(0, 2)
    put_settlement(game, 1, c1)  # a rival building: roads may end there but not pass it
    s = game.state
    dist, first = road_distances(s, 0)
    assert dist[0] == 0 and first[0] == -1 and dist[c1] == 1 and first[c1] == e1
    for c, d in dist.items():
        if d == 0:
            continue
        # some neighbour one road closer, joined by a free edge, that the path may pass
        assert any(
            dist.get(n) == d - 1
            and s.edge_owner[e] < 0
            and (s.corner_owner[n] < 0 or s.corner_owner[n] == 0)
            for e, n in CORNER_LINKS[c]
        )
        assert first[c] in [e for e, _ in CORNER_LINKS[0]]


def test_bot_builds_the_first_road_of_a_shortest_path_to_its_target():
    game = post_setup_game()
    put_settlement(game, 0, 0)
    bot = StrategicHeuristic("expansion")
    before = road_distances(game.state, 0)[0]
    targets = [t for t in bot.site_targets(game.state, 0) if t[2] >= 0]
    assert targets, "some site needs roads"
    _, target, edge, _ = targets[0]
    roads = [A.ROAD_AT[e] for e, _ in CORNER_LINKS[0]]
    assert bot._planned_road(game.state, 0, roads) == A.ROAD_AT[edge]
    put_road(game, 0, edge)
    assert road_distances(game.state, 0)[0][target] == before[target] - 1


def test_contested_winnable_sites_rank_higher_for_the_contest_bot():
    game = post_setup_game()
    put_settlement(game, 0, 0)
    mine = road_distances(game.state, 0)[0]
    target = next(c for c in sorted(mine) if mine[c] == 2 and distance_rule_ok(game.state, c))
    # a rival road whose end is two roads from the target and far from seat 0: an even race
    for c in range(NUM_CORNERS):
        if mine.get(c, 9) <= 3 or game.state.corner_owner[c] >= 0:
            continue
        if road_distances(game.state, 1, {c})[0].get(target) == 2:
            edge = next(e for e, n in CORNER_LINKS[c] if mine.get(n, 9) > 3)
            break
    calm, racer = StrategicHeuristic("city"), StrategicHeuristic("contest")
    alone = {
        b: {c: v for v, c, _, _ in b.site_targets(game.state, 0)}[target] for b in (calm, racer)
    }
    put_road(game, 1, edge)
    raced = {
        b: {c: (v, win) for v, c, _, win in b.site_targets(game.state, 0)}[target]
        for b in (calm, racer)
    }
    for bot in (calm, racer):
        value, winnable = raced[bot]
        assert winnable
        assert value == pytest.approx(alone[bot] * (1 + bot.style.contest))


def _trail_position():
    """Seat 0: a settlement at corner 0 and a three-road trail from it (longest road race)."""
    game = post_setup_game()
    put_settlement(game, 0, 0)
    for e, _ in _path(0, 3):
        put_road(game, 0, e)
    s = game.state
    roads = [A.ROAD_AT[e] for e in road_edges(s, 0)]
    lengthening = set()
    for a in roads:
        trial = s.copy()
        trial.edge_owner[a.edge] = 0
        if longest_road_length(trial, 0) > s.road_lengths[0]:
            lengthening.add(a.edge)
    assert lengthening and len(lengthening) < len(roads)
    return game, roads, lengthening


def _flat_values(bot, special: dict[int, float] | None = None):
    special = special or {}
    bot.corner_value = lambda s, c, owned=(), seat=None: special.get(c, 10.0)


def _branch_site(game, lengthening) -> int:
    """A free site whose shortest path starts with a road that does not lengthen the trail."""
    dist, first = road_distances(game.state, 0)
    return next(
        c
        for c in sorted(dist)
        if dist[c] >= 1
        and first[c] not in lengthening
        and game.state.corner_owner[c] < 0
        and distance_rule_ok(game.state, c)
    )


def test_racing_for_longest_road_extends_the_trail_when_sites_are_alike():
    game, roads, lengthening = _trail_position()
    bot = StrategicHeuristic("contest")
    _flat_values(bot)
    assert bot._road_race(game.state, 0)
    assert bot._best_road(game.state, 0, roads).edge in lengthening


def test_racing_bot_branches_for_a_much_better_site():
    game, roads, lengthening = _trail_position()
    bot = StrategicHeuristic("contest")
    site = _branch_site(game, lengthening)
    _flat_values(bot, {site: 100.0})
    choice = bot._best_road(game.state, 0, roads)
    assert choice.edge not in lengthening and bot.road_target == site


def test_without_a_longest_road_push_branching_is_free():
    game, roads, lengthening = _trail_position()
    bot = StrategicHeuristic("city")  # does not race for longest road
    site = _branch_site(game, lengthening)
    _flat_values(bot, {site: 15.0})  # better, but not by much
    assert bot._best_road(game.state, 0, roads).edge == road_distances(game.state, 0)[1][site]


def test_roads_keep_their_target_unless_it_is_clearly_beaten():
    game = post_setup_game()
    put_settlement(game, 0, 0)
    bot = StrategicHeuristic("city")
    _flat_values(bot)
    roads = [A.ROAD_AT[e] for e, _ in CORNER_LINKS[0]]
    first = bot._best_road(game.state, 0, roads)
    target = bot.road_target
    assert target is not None
    dist, first_edges = road_distances(game.state, 0)
    rival = next(
        c
        for c in sorted(dist)
        if c != target
        and dist[c] == dist[target]
        and first_edges[c] != first.edge
        and distance_rule_ok(game.state, c)
    )
    _flat_values(bot, {rival: 13.0})  # 1.3x better: below the switch margin
    assert bot._best_road(game.state, 0, roads) == first and bot.road_target == target
    _flat_values(bot, {rival: 20.0})  # 2x better: switch
    assert bot._best_road(game.state, 0, roads).edge == first_edges[rival]
    assert bot.road_target == rival


def test_every_style_discounts_sites_a_rival_will_reach_first():
    game = post_setup_game()
    put_settlement(game, 0, 0)
    bot = StrategicHeuristic("devcard")  # contest 0: no racing bonus, but no lost races
    assert bot.style.contest == 0.0
    _flat_values(bot)
    mine = road_distances(game.state, 0)[0]
    for target in sorted(c for c in mine if mine[c] == 3 and distance_rule_ok(game.state, c)):
        # a rival road ending next to the target (one road away), off seat 0's path
        for _, near in CORNER_LINKS[target]:
            for edge, beyond in CORNER_LINKS[near]:
                if beyond == target or game.state.edge_owner[edge] >= 0 or mine.get(near, 9) < 2:
                    continue
                trial = copy.deepcopy(game)
                put_road(trial, 1, edge)
                if road_distances(trial.state, 0)[0].get(target) != 3:
                    continue
                before = {c: v for v, c, _, _ in bot.site_targets(game.state, 0)}[target]
                after = {c: v for v, c, _, _ in bot.site_targets(trial.state, 0)}[target]
                assert after == pytest.approx(before * LOST_RACE)
                return
    raise AssertionError("no position found")


def _corner_without(resource: int, having: int) -> int:
    for c in range(NUM_CORNERS):
        kinds = [BOARD.tile_resource[t] for t in CORNER_TILES[c]]
        if resource not in kinds and having in kinds and DESERT not in kinds and len(kinds) == 3:
            return c
    raise AssertionError("no such corner")


def test_cards_of_resources_the_bot_does_not_produce_are_worth_more():
    game = post_setup_game()
    put_settlement(game, 1, _corner_without(resource=1, having=0))  # lumber, no brick
    bot = StrategicHeuristic("city")
    s = game.state
    hand = [1, 1, 0, 0, 0]
    only_city = {"city": 3.2}  # neither card matters to the city
    plus_brick = bot.hand_value(s, 1, [1, 2, 0, 0, 0], only_city)
    plus_lumber = bot.hand_value(s, 1, [2, 1, 0, 0, 0], only_city)
    assert plus_brick > plus_lumber > bot.hand_value(s, 1, hand, only_city)


def test_gives_more_than_it_gets_only_to_get_safe_from_the_robber():
    def offer_game(extra_wool: int) -> Game:
        game = post_setup_game(config=EngineConfig(allow_domestic_trade=True))
        put_settlement(game, 3, 0)
        give(game, 0, (0, 0, 0, 1, 0))
        give(game, 3, (2, 2, extra_wool, 0, 0))
        # seat 0 offers one grain for three wool; seat 3 answers last (three rolls to come)
        game.step(
            Action(ActionType.PROPOSE_TRADE, trade=TradeOffer((0, 0, 0, 1, 0), (0, 0, 3, 0, 0)))
        )
        while game.state.decision_player != 3:
            game.step(A.REJECT_TRADE)
        return game

    bot = StrategicHeuristic("expansion")
    bot.goal = "settlement"
    risky = offer_game(extra_wool=5)  # 9 cards: the trade leaves 7, safe from a 7
    s = risky.state
    assert bot.robber_risk(s, 3, s.hands[3], bot._feasible(s, 3)) > 0
    assert bot.act(risky, 3, risky.legal_actions()) == A.ACCEPT_TRADE
    safe = offer_game(extra_wool=3)  # 7 cards: no robber risk, three for one is a bad price
    assert bot.act(safe, 3, safe.legal_actions()) != A.ACCEPT_TRADE


def test_caution_weighs_how_much_the_trade_helps_a_leading_partner():
    game = post_setup_game(config=EngineConfig(allow_domestic_trade=True))
    # seat 0 leads (6 VP) and produces everything but brick; it asks for the brick it lacks
    for corner in (0, 20, 40):
        put_settlement(game, 0, corner, city=True)
    put_settlement(game, 1, 10)
    give(game, 0, (2, 0, 2, 2, 2))
    give(game, 1, (0, 3, 0, 0, 0))
    s = game.state
    trade = ((0, 1, 0, 0, 0), (0, 0, 0, 0, 1))  # seat 1 gives a brick for an ore
    careless, careful = StrategicHeuristic("expansion"), StrategicHeuristic("contest")
    object.__setattr__(
        careless,
        "style",
        STYLES["expansion"].__class__(**{**STYLES["expansion"].__dict__, "caution": 0.0}),
    )
    v_careless = careless.trade_value(s, 1, *trade, partner=0)
    v_careful = careful.trade_value(s, 1, *trade, partner=0)
    v_anonymous = careful.trade_value(s, 1, *trade, partner=None)
    assert v_careless is not None and v_careful is not None and v_anonymous is not None
    assert v_careful < v_anonymous  # the leader's gain counts against the trade


@pytest.mark.parametrize("name", STYLED_BOTS)
def test_decisions_never_depend_on_opponents_hidden_cards(name):
    """Shuffling the opponents' hands (sizes kept) never changes a styled bot's decision."""
    rng = random.Random(3)
    agents = [
        make_agent(name),
        make_agent("heuristic"),
        make_agent("heuristic_city"),
        make_agent("random"),
    ]
    game = Game(RULES, 11)
    for seat, agent in enumerate(agents):
        agent.reset(game, seat, seat)
    checked = 0
    while not game.is_over and game.num_steps < 2500:
        seat = game.state.decision_player
        legal = game.legal_actions()
        if seat == 0 and rng.random() < 0.3:
            twin_game = copy.deepcopy(game)
            s = twin_game.state
            for q in range(1, NUM_PLAYERS):
                cards = [r for r in range(NUM_RESOURCES) for _ in range(s.hands[q][r])]
                total = s.bank[:]
                for r in range(NUM_RESOURCES):
                    total[r] += s.hands[q][r]
                pool = [r for r in range(NUM_RESOURCES) for _ in range(total[r])]
                new = rng.sample(pool, len(cards))
                s.hands[q] = [new.count(r) for r in range(NUM_RESOURCES)]
                s.bank = [total[r] - s.hands[q][r] for r in range(NUM_RESOURCES)]
            twin_game.set_state(s)
            twin = copy.deepcopy(agents[0])
            twin_legal = twin_game.legal_actions()
            if twin_legal == legal:
                assert twin.act(twin_game, 0, twin_legal) == copy.deepcopy(agents[0]).act(
                    game, 0, legal
                )
                checked += 1
        game.step(agents[seat].act(game, seat, legal))
    assert checked > 20


def test_contest_bot_plays_legal_competent_games():
    wins = 0
    for i in range(8):
        agents = [make_agent("heuristic") for _ in range(4)]
        agents[i % 4] = make_agent("heuristic_contest")
        game, _ = play_tracked(agents, 500 + i, RULES)
        wins += game.winner == i % 4
        assert game.is_over
    assert wins >= 1
    assert Phase


def test_a_trail_past_two_good_sites_beats_one_slightly_better_site():
    game = post_setup_game()
    put_settlement(game, 0, 0)
    s = game.state
    bot = StrategicHeuristic("city")  # no longest-road term: sites alone decide
    (e1, _), (_, c2), _, (_, c4) = _path(0, 4)
    other = next(e for e, _ in CORNER_LINKS[0] if e != e1)
    far = next(
        n for _, n in CORNER_LINKS[next(c for ee, c in CORNER_LINKS[0] if ee == other)] if n != 0
    )
    roads = [A.ROAD_AT[e] for e, _ in CORNER_LINKS[0]]
    bot.corner_value = lambda s_, c, owned=(), seat=None, v={c2: 10.0, c4: 10.0, far: 15.0}: v.get(
        c, 0.0
    )
    values = bot.road_values(s, 0, roads)
    assert values[e1][0] == pytest.approx(10 / 3 + 10 / 5)  # both sites on one trail
    assert values[other][0] == pytest.approx(15 / 3)
    assert bot._best_road(s, 0, roads).edge == e1
    bot.road_target = None
    bot.corner_value = lambda s_, c, owned=(), seat=None, v={c2: 10.0, far: 15.0}: v.get(c, 0.0)
    assert bot._best_road(s, 0, roads).edge == other  # one site each: the better one wins
