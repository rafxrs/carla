"""Strategy-styled heuristic bots: teachers for strategy-conditioned imitation and league members.

Each `StrategicHeuristic` follows one coherent plan at a time. A plan is a goal purchase (city,
settlement, road toward a site, development card) chosen by a style-specific value divided by
the rounds until it is affordable, so a goal that would take too long yields to a cheaper one
(fallback). The bot keeps its goal unless another one scores `SWITCH_MARGIN` times higher
(coherence), reserves the cards the goal needs (it does not spend, discard, or trade them away),
trades only surplus toward the goal, and makes other purchases only when they leave the
reserved cards untouched.

Styles:
- city: grain and ore, upgrades to cities first, development cards as the fallback.
- expansion: lumber and brick, roads and settlements, contests longest road.
- devcard: wool, grain and ore, buys development cards, plays knights for largest army.
- contest: races opponents to contested sites, denies them good spots, contests longest road.

Every style plans roads: it picks a target site (value over the roads needed to reach it)
and builds the first road of a shortest free path toward it instead of branching locally.
`Style.contest` weighs the race: a site a rival can reach about as fast is worth more when the
bot can get there first (taking it also denies it) and less when the rival is clearly closer.
Roads built for longest road extend the longest trail.

Trades are valued, not just counted. A hand's value is its best goal score over every goal
(so future goals count, not only the current one), plus a small premium for cards of
resources the bot barely produces, minus the expected loss to a 7 before its next turn when
the hand is above the discard limit. A trade must raise that value, cost fewer cards than the
bank or a port, and, with a known partner, outweigh the partner's gain: the bot scores the
trade from the partner's seat (as if it played there, with a hand estimated from public
information only) and weighs it by `Style.caution` and the partner's standing.

Trading is demand-aware: offers and counteroffers are public, so the bot remembers what each
seat asked for (wants) and offered (holds) since its own previous turn. A counteroffer, or a
second offer after a failed negotiation, gives a card the other side asked for and, as the price
of a card that side wants, asks for two cards toward its own goal (falling back to one, and then
to an ordinary offer of other terms). It never repeats its own terms within a turn, makes at most
`max_offers` offers a turn, and does not trade with a seat close to winning.

Like every agent, it reads only public information and its own cards. Decisions are
deterministic given the game seed.

Perturbed copies (`heuristic_city~0.2` in the registry) draw new style parameters around their
style's at every `reset` (`perturb_style`), so one name covers a family of nearby players: the
same plan structure with different resource tastes, goal values, rival racing and caution.
"""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, replace

from carla.agents.base import Agent
from carla.engine.actions import ROAD_AT, Action, ActionType, TradeOffer
from carla.engine.constants import (
    CITY_COST,
    DESERT,
    DEV_CARD_COST,
    GENERIC_PORT,
    NUM_PLAYERS,
    NUM_RESOURCES,
    PIPS,
    ROAD_COST,
    SETTLEMENT_COST,
    DevCard,
    Resource,
)
from carla.engine.game import Game
from carla.engine.rules import (
    city_corners,
    distance_rule_ok,
    legal_trade_offer,
    longest_road_length,
    road_edges,
    settlement_corners,
    trade_ratios,
    victory_points,
)
from carla.engine.state import GameState, Phase
from carla.engine.topology import (
    CORNER_LINKS,
    CORNER_NEIGHBORS,
    CORNER_TILES,
    EDGE_CORNERS,
    NUM_CORNERS,
    TILE_CORNERS,
)

_T = ActionType
GOAL_COSTS = {
    "city": CITY_COST,
    "settlement": SETTLEMENT_COST,
    "road": ROAD_COST,
    "dev": DEV_CARD_COST,
}
SWITCH_MARGIN = 1.5


@dataclass(frozen=True)
class Style:
    name: str
    resource_weights: tuple[float, ...]
    """Value of one pip of each resource (lumber, brick, wool, grain, ore)."""
    goal_values: dict
    """Base value of each goal before dividing by the rounds until it is affordable."""
    knight_eagerness: float
    """0: knights only against a robber on own tiles; 1: play every knight early."""
    longest_road: bool
    """Build extra roads to take or keep longest road."""
    contest: float = 0.3
    """Weight of racing rivals to contested sites (and denying them); 0 ignores rivals."""
    caution: float = 0.5
    """Weight of a trade partner's estimated gain, scaled by its standing."""


STYLES = {
    "city": Style(
        "city",
        (0.7, 0.7, 0.6, 1.35, 1.45),
        {"city": 3.2, "settlement": 2.0, "road": 0.9, "dev": 1.1},
        0.2,
        False,
        contest=0.2,
    ),
    "expansion": Style(
        "expansion",
        (1.4, 1.4, 0.9, 1.0, 0.55),
        {"city": 1.5, "settlement": 3.2, "road": 1.7, "dev": 0.5},
        0.2,
        True,
        contest=0.5,
    ),
    "devcard": Style(
        "devcard",
        (0.65, 0.65, 1.25, 1.2, 1.25),
        {"city": 2.4, "settlement": 2.6, "road": 1.0, "dev": 2.0},
        1.0,
        False,
        contest=0.0,
    ),
    "contest": Style(
        "contest",
        (1.3, 1.3, 1.0, 1.0, 0.6),
        {"city": 1.6, "settlement": 3.4, "road": 2.0, "dev": 0.5},
        0.5,
        True,
        contest=1.0,
        caution=1.0,
    ),
}


def perturb_style(style: Style, scale: float, rng: random.Random) -> Style:
    """A nearby style: resource weights and goal values scaled by exp(N(0, scale)) each,
    knight eagerness, rival racing and trade caution shifted by N(0, scale) and kept in [0, 1].
    Whether the style races for longest road stays, so the plan's character is kept."""
    if scale <= 0:
        return style

    def scaled(x: float) -> float:
        return x * math.exp(rng.gauss(0.0, scale))

    def shifted(x: float) -> float:
        return min(1.0, max(0.0, x + rng.gauss(0.0, scale)))

    return replace(
        style,
        name=f"{style.name}~{scale:g}",
        resource_weights=tuple(scaled(w) for w in style.resource_weights),
        goal_values={goal: scaled(v) for goal, v in style.goal_values.items()},
        knight_eagerness=shifted(style.knight_eagerness),
        contest=shifted(style.contest),
        caution=shifted(style.caution),
    )


ROADS_AHEAD = 4
"""Roads ahead the site planner looks (for the bot and for its rivals)."""
LOST_RACE = 0.4
"""Value factor of a site a rival will reach first (every style: roads there become stubs)."""
LONGEST_ROAD_WEIGHT = 0.6
"""While racing for longest road, worth of one more trail length relative to the best site:
a branch wins only when its site beats the extension's by more than this share of the best."""
SCARCITY_WEIGHT = 0.15
COMPLEMENT_WEIGHT = 0.3
"""Value per pip of balanced production: lumber with brick 1:1, ore with grain 3:2."""
REPEAT_NUMBER = 0.8
"""Factor on a hex whose number the seat already collects on (unless the resources pair up)."""
EXPANSION_WEIGHT = 0.6
"""Setup: weight of the best site the placement can expand to (two decent spots beat one)."""
STRENGTH_PRODUCTION = 1.0
"""A rival's long-term strength: public points plus this times its cards per round."""
_PAIRS = {0: 1, 1: 0, 3: 4, 4: 3}
"""Complementary resources (lumber-brick, grain-ore): repeated numbers on them are wanted."""
"""Value of holding a card, per style weight, for a resource the seat does not produce."""
TRADE_MARGIN = 0.02
"""Least net value gain for a trade (ties and noise are not worth helping a rival)."""


def road_distances(
    s: GameState, seat: int, start: set[int] | None = None, depth: int = ROADS_AHEAD
) -> tuple[dict[int, int], dict[int, int]]:
    """Fewest new roads `seat` needs to reach each corner (over free edges, never through a
    rival's building), and the first edge of one shortest path (-1 at distance 0). The
    network is the seat's buildings and road ends, or `start`."""
    if start is None:
        start = {c for c in range(NUM_CORNERS) if s.corner_owner[c] == seat}
        start |= {
            c for e in range(len(s.edge_owner)) if s.edge_owner[e] == seat for c in EDGE_CORNERS[e]
        }
    dist = dict.fromkeys(start, 0)
    first = dict.fromkeys(start, -1)
    frontier = sorted(start)
    for d in range(1, depth + 1):
        nxt = []
        for c in frontier:
            if s.corner_owner[c] >= 0 and s.corner_owner[c] != seat:
                continue
            for edge, far in CORNER_LINKS[c]:
                if s.edge_owner[edge] >= 0 or far in dist:
                    continue
                dist[far] = d
                first[far] = edge if first[c] < 0 else first[c]
                nxt.append(far)
        frontier = nxt
    return dist, first


_RARITY: dict[int, list[float]] = {}


def _rarity(board) -> list[float]:
    """Per resource: how scarce it is on this board (fewer pips than average: above 1)."""
    key = id(board)
    if key not in _RARITY:
        pips = [0.0] * NUM_RESOURCES
        for r, n in zip(board.tile_resource, board.tile_number, strict=True):
            if r != DESERT:
                pips[r] += PIPS[n]
        mean = sum(pips) / NUM_RESOURCES
        _RARITY.clear()  # one board at a time is enough
        _RARITY[key] = [min(1.25, max(0.8, (mean / max(p, 1.0)) ** 0.5)) for p in pips]
    return _RARITY[key]


def _own_numbers(s: GameState, seat: int, exclude: int) -> dict[int, set[int]]:
    """Number -> resources the seat collects on it (buildings other than `exclude`)."""
    out: dict[int, set[int]] = {}
    for c, owner in enumerate(s.corner_owner):
        if owner != seat or c == exclude:
            continue
        for t in CORNER_TILES[c]:
            r = s.board.tile_resource[t]
            if r != DESERT:
                out.setdefault(s.board.tile_number[t], set()).add(r)
    return out


def _production(s: GameState, seat: int) -> list[float]:
    """Expected cards per round by resource (public buildings; robber tile blocked)."""
    out = [0.0] * NUM_RESOURCES
    for corner, owner in enumerate(s.corner_owner):
        if owner != seat:
            continue
        for tile in CORNER_TILES[corner]:
            r = s.board.tile_resource[tile]
            if r != DESERT and tile != s.robber_tile:
                out[r] += s.corner_building[corner] * PIPS.get(s.board.tile_number[tile], 0) / 9
    return out


class StrategicHeuristic(Agent):
    """A heuristic bot with a coherent, style-specific plan (see the module docstring)."""

    perturbable = True
    """The registry may build perturbed copies (`<name>~<scale>`)."""

    def __init__(self, style: str) -> None:
        if style not in STYLES:
            raise ValueError(f"unknown heuristic style {style!r}; known: {sorted(STYLES)}")
        self.base_style = self.style = STYLES[style]
        self.perturbation = 0.0
        """Relative spread of the style drawn at every reset (0: play the style itself)."""
        self.name = f"heuristic_{style}"
        self.goal: str | None = None
        self.goal_changes = 0
        self.multi_card_offers = True
        """Offer two cards for one when well stocked (off for one-for-one policy heads)."""
        self.demand_aware = True
        """Use what other seats asked for and offered when composing counter and second offers."""
        self.max_offers = 2
        """Offers the bot opens per turn (the engine cap applies too)."""
        self._game: Game | None = None
        self.road_target: int | None = None
        """Site the bot's roads are heading for (kept unless clearly beaten)."""

    def reset(self, game: Game, seat: int, seed: int) -> None:
        self.road_target = None
        self.goal = None
        self.goal_changes = 0
        self.style = perturb_style(
            self.base_style, self.perturbation, random.Random(f"{seed}:style:{seat}")
        )

    # ------------------------------------------------------------------ valuation

    def corner_value(
        self, s: GameState, corner: int, owned: Sequence[float] = (), seat: int | None = None
    ) -> float:
        """Style-weighted production of a corner. Resources the board has little of count
        more, and resources the seat lacks (grain most); with `seat`, a hex on a number the
        seat already collects counts less unless the resources pair up (lumber-brick,
        grain-ore), balanced production of those pairs earns a bonus, and a 2:1 port is worth
        more the more of its resource the seat would produce."""
        weights, rarity = self.style.resource_weights, _rarity(s.board)
        numbers = _own_numbers(s, seat, corner) if seat is not None else {}
        gained = [0.0] * NUM_RESOURCES
        value, kinds = 0.0, set()
        for t in CORNER_TILES[corner]:
            r = s.board.tile_resource[t]
            if r == DESERT:
                continue
            number = s.board.tile_number[t]
            pips = PIPS[number] * (0.5 if t == s.robber_tile else 1.0)
            scarcity = 1.0
            if owned and owned[r] == 0:
                scarcity += (
                    0.6 if r == Resource.GRAIN else 0.35
                )  # grain is in every purchase but roads
            repeat = numbers.get(number)
            if repeat and not any(_PAIRS.get(r) == q or q == r for q in repeat):
                pips *= REPEAT_NUMBER
            value += pips * weights[r] * rarity[r] * scarcity
            gained[r] += pips
            kinds.add(r)
        if seat is not None and owned:
            have = [9 * x for x in owned]
            now = [have[r] + gained[r] for r in range(NUM_RESOURCES)]
            roads = min(now[0], now[1]) - min(have[0], have[1])
            cities = min(now[4] / 3, now[3] / 2) - min(have[4] / 3, have[3] / 2)
            value += COMPLEMENT_WEIGHT * (2 * roads + 5 * cities)
        port = s.board.corner_port[corner]
        if port == GENERIC_PORT:
            value += 1.0
        elif port >= 0:
            produced = (9 * owned[port] if owned else 0.0) + gained[port]
            value += weights[port] * min(6.0, 1.0 + 0.35 * produced) - 0.5
        return value + 1.2 * len(kinds)

    def placement_value(self, s: GameState, seat: int, corner: int) -> float:
        """Setup: the corner's value plus `EXPANSION_WEIGHT` times the best site it can reach
        with roads (two or more roads away, with the race factors of `site_targets`)."""
        owned = _production(s, seat)
        room = max(
            (score for score, _, _, _ in self.site_targets(s, seat, {corner}, distance=2)),
            default=0.0,
        )
        return self.corner_value(s, corner, owned, seat) + EXPANSION_WEIGHT * room

    def _road_score(self, s: GameState, seat: int, edge: int) -> float:
        owned = _production(s, seat)
        best = 0.0
        for corner in EDGE_CORNERS[edge]:
            for site in (corner, *CORNER_NEIGHBORS[corner]):
                if s.corner_owner[site] < 0 and distance_rule_ok(s, site):
                    near = site == corner
                    best = max(best, self.corner_value(s, site, owned) / (1 if near else 2))
        return best

    def site_targets(
        self, s: GameState, seat: int, start: set[int] | None = None, distance: int = 0
    ) -> list[tuple[float, int, int, bool]]:
        """(score, corner, first edge, winnable race) of each free legal site within reach,
        best first. Score: corner value over (1 + roads needed), raised by `contest` when a
        rival can reach the site about as fast but not faster (winning the race also denies
        it), and cut to `LOST_RACE` when a rival is clearly closer."""
        mine, first = road_distances(s, seat, start)
        rival = self._rival_distances(s, seat)
        owned = _production(s, seat)
        out = []
        for c, d in mine.items():
            if d < distance or s.corner_owner[c] >= 0 or not distance_rule_ok(s, c):
                continue
            value = self.corner_value(s, c, owned, seat)
            r = rival.get(c)
            contested = r is not None and r <= d + 1
            if contested:
                value *= (1 + self.style.contest) if d <= r else LOST_RACE
            out.append((value / (1 + d), c, first[c], contested and d <= r))
        return sorted(out, key=lambda x: (-x[0], x[1]))

    def _planned_road(
        self, s: GameState, seat: int, roads: list[Action], start: set[int] | None = None
    ) -> Action | None:
        """First road of a shortest path to the best site that needs roads."""
        legal = {a.edge: a for a in roads}
        for _, _, edge, _ in self.site_targets(s, seat, start):
            if edge in legal:
                return legal[edge]
        return None

    def _race_target(self, s: GameState, seat: int) -> bool:
        """The best site needing roads is contested and the bot can win the race to it."""
        for _, _, edge, winnable in self.site_targets(s, seat):
            if edge >= 0:
                return winnable
        return False

    def road_values(
        self, s: GameState, seat: int, roads: list[Action], start: set[int] | None = None
    ) -> dict[int, tuple[float, int | None]]:
        """Value of each legal road and the site it heads for, by planning trails: every free
        simple path of up to `ROADS_AHEAD` roads that the road starts is scored, and the road
        is worth its best path. A path's score is the best set of sites along it that the
        distance rule allows (each worth corner value over 1 + roads to it, with the race
        factors of `site_targets`; the committed target counts `SWITCH_MARGIN` times), plus,
        while racing for longest road, `LONGEST_ROAD_WEIGHT` times the best site score per
        trail length the path adds (discounted like sites). So the bot extends its trail
        unless a branch leads to clearly better corners, and branches freely when longest
        road is not in play."""
        legal = sorted({a.edge for a in roads})
        owned = _production(s, seat)
        rival = self._rival_distances(s, seat)
        network = start if start is not None else self._network(s, seat)
        racing = start is None and self.style.longest_road and self._road_race(s, seat)
        trial = s.copy() if racing else None
        now = s.road_lengths[seat]
        base: dict[int, float] = {}
        scale = 0.0

        def site(c: int, k: int) -> float:
            nonlocal scale
            if c not in base:
                legal_site = s.corner_owner[c] < 0 and distance_rule_ok(s, c)
                base[c] = self.corner_value(s, c, owned, seat) if legal_site else 0.0
            value = base[c]
            if not value:
                return 0.0
            r = rival.get(c)
            if r is not None and r <= k + 1:
                value *= (1 + self.style.contest) if k <= r else LOST_RACE
            if start is None and c == self.road_target:
                value *= SWITCH_MARGIN
            value /= 1 + k
            scale = max(scale, value)
            return value

        paths: dict[int, list[tuple[float, float, int | None]]] = {e: [] for e in legal}

        def walk(root, corner, k, seen, take, skip, top, units, length):
            paths[root].append((max(take, skip), units, top[1]))
            if k == ROADS_AHEAD or (s.corner_owner[corner] >= 0 and s.corner_owner[corner] != seat):
                return
            for edge, nxt in CORNER_LINKS[corner]:
                if s.edge_owner[edge] >= 0 or nxt in seen:
                    continue
                self._step(
                    root,
                    edge,
                    nxt,
                    k + 1,
                    seen,
                    take,
                    skip,
                    top,
                    units,
                    length,
                    site,
                    walk,
                    trial,
                    seat,
                )

        for edge in legal:
            a, b = EDGE_CORNERS[edge]
            origin, far = (a, b) if a in network else (b, a)
            self._step(
                edge,
                edge,
                far,
                1,
                {origin},
                float("-inf"),
                0.0,
                (0.0, None),
                0.0,
                now,
                site,
                walk,
                trial,
                seat,
            )
        out = {}
        for edge in legal:
            value, target = 0.0, None
            for sites, units, top in paths[edge]:
                v = sites + LONGEST_ROAD_WEIGHT * (scale or 1.0) * units
                if v > value:
                    value, target = v, top
            out[edge] = (value, target)
        return out

    @staticmethod
    def _step(root, edge, corner, k, seen, take, skip, top, units, length, site, walk, trial, seat):
        """Advance a planned trail by `edge` to `corner` (the k-th road): update the best
        distance-rule site sets (ending with or without a site here), the best site on the
        path and, while racing, the longest-road units; then continue the walk."""
        value = site(corner, k)
        take, skip = (skip + value if value else float("-inf")), max(take, skip)
        if value > top[0]:
            top = (value, corner)
        if trial is not None:
            trial.edge_owner[edge] = seat
            longer = longest_road_length(trial, seat)
            units += max(0, longer - length) * 2 / (1 + k)
            length = max(length, longer)
        walk(root, corner, k, seen | {corner}, take, skip, top, units, length)
        if trial is not None:
            trial.edge_owner[edge] = -1

    def _rival_distances(self, s: GameState, seat: int) -> dict[int, int]:
        rival: dict[int, int] = {}
        for q in range(NUM_PLAYERS):
            if q != seat:
                for c, d in road_distances(s, q)[0].items():
                    rival[c] = min(d, rival.get(c, d))
        return rival

    @staticmethod
    def _network(s: GameState, seat: int) -> set[int]:
        """Corners a new road of `seat` may start from."""
        out = {c for c in range(NUM_CORNERS) if s.corner_owner[c] == seat}
        for e, owner in enumerate(s.edge_owner):
            if owner == seat:
                out |= {c for c in EDGE_CORNERS[e] if s.corner_owner[c] in (-1, seat)}
        return out

    def _best_road(self, s: GameState, seat: int, roads: list[Action]) -> Action:
        setup = s.phase == Phase.SETUP_ROAD
        values = self.road_values(s, seat, roads, {s.setup_corner} if setup else None)
        edge = max(values, key=lambda e: (values[e][0], -e))
        if values[edge][0] > 0:
            if not setup:
                self.road_target = values[edge][1]
            return ROAD_AT[edge]
        return max(roads, key=lambda a: (self._road_score(s, seat, a.edge), -a.edge))

    # ------------------------------------------------------------------ plan

    def _feasible(self, s: GameState, seat: int) -> dict[str, float]:
        """Goals that make progress now, with their style values."""
        values = dict(self.style.goal_values)
        out = {}
        if s.cities_left[seat] and city_corners(s, seat):
            out["city"] = values["city"]
        if s.settlements_left[seat] and settlement_corners(s, seat):
            out["settlement"] = values["settlement"]
        if s.roads_left[seat] and s.settlements_left[seat] and road_edges(s, seat):
            roads = road_edges(s, seat)
            if not settlement_corners(s, seat) and any(
                self._road_score(s, seat, e) > 0 for e in roads
            ):
                out["road"] = values["road"] + 1.0  # roads unlock the next settlement
            elif self.style.contest and self._race_target(s, seat):
                out["road"] = values["road"] + 2.0 * self.style.contest  # win the race
            elif self.style.longest_road and self._road_race(s, seat):
                out["road"] = values["road"]
        if any(s.dev_deck):
            out["dev"] = values["dev"]
        return out

    def _road_race(self, s: GameState, seat: int) -> bool:
        """Whether one or two roads would take or defend longest road."""
        holder = s.longest_road_owner
        mine = s.road_lengths[seat]
        if holder == seat:
            rival = max(s.road_lengths[p] for p in range(NUM_PLAYERS) if p != seat)
            return rival >= mine - 1
        target = max(5, s.road_lengths[holder] + 1 if holder >= 0 else 5)
        return target - mine <= 2

    def _rounds(
        self, s: GameState, seat: int, cost: tuple[int, ...], hand: Sequence[float] | None = None
    ) -> float:
        """Rounds until `hand` (the seat's own by default) affords `cost`."""
        hand = s.hands[seat] if hand is None else hand
        rates = _production(s, seat)
        ratios = trade_ratios(s, seat)
        missing = [max(0, cost[r] - hand[r]) for r in range(NUM_RESOURCES)]
        # Surplus that maritime trade can turn into missing cards.
        trades = sum(
            int(hand[r] - cost[r]) // ratios[r] for r in range(NUM_RESOURCES) if hand[r] > cost[r]
        )
        short = max(0, sum(missing) - trades)
        if short == 0:
            return 0.0
        worst = 0.0
        for r in range(NUM_RESOURCES):
            if missing[r]:
                worst = max(worst, missing[r] / max(rates[r], 0.15))
        return min(worst, 12.0) * short / max(1, sum(missing))

    def plan(self, s: GameState, seat: int) -> str:
        """The current goal: keep it unless infeasible or clearly beaten."""
        feasible = self._feasible(s, seat)
        if not feasible:
            self.goal = None
            return "dev"
        missing_vp = s.config.vp_to_win - victory_points(s, seat)
        scores = {}
        for goal, value in feasible.items():
            if missing_vp <= 2 and goal in ("city", "settlement"):
                value *= 1.5  # Close to winning: points first.
            scores[goal] = value / (1.0 + self._rounds(s, seat, GOAL_COSTS[goal]))
        best = max(scores, key=lambda g: (scores[g], g))
        if self.goal in scores and scores[best] < SWITCH_MARGIN * scores[self.goal]:
            return self.goal
        if best != self.goal:
            self.goal_changes += 1
        self.goal = best
        return best

    def reserved(self, s: GameState, seat: int, goal: str | None = None) -> list[int]:
        goal = goal or self.goal or "dev"
        cost = GOAL_COSTS[goal]
        hand = s.hands[seat]
        return [min(hand[r], cost[r]) for r in range(NUM_RESOURCES)]

    def _keeps_reserve(self, s: GameState, seat: int, cost: tuple[int, ...]) -> bool:
        hand, keep = s.hands[seat], self.reserved(s, seat)
        return all(hand[r] - cost[r] >= keep[r] for r in range(NUM_RESOURCES))

    # ------------------------------------------------------------------ decisions

    def act(self, game: Game, seat: int, legal: Sequence[Action]) -> Action:
        self._game = game
        s = game.state
        by_type: dict[int, list[Action]] = {}
        for a in legal:
            by_type.setdefault(a.type, []).append(a)
        if s.phase == Phase.SETUP_SETTLEMENT:
            return max(
                by_type[_T.BUILD_SETTLEMENT],
                key=lambda a: (self.placement_value(s, seat, a.corner), -a.corner),
            )
        if s.phase in (Phase.SETUP_ROAD, Phase.ROAD_BUILDING):
            return self._best_road(s, seat, by_type[_T.BUILD_ROAD])
        if s.phase == Phase.DISCARD:
            return self._discard(s, seat, by_type[_T.DISCARD])
        if s.phase == Phase.MOVE_ROBBER:
            return self._robber(s, seat, by_type[_T.MOVE_ROBBER])
        if s.phase == Phase.PRE_ROLL:
            knight = self._knight(s, seat, by_type, before_roll=True)
            return knight or by_type[_T.ROLL_DICE][0]
        if s.phase == Phase.TRADE_RESPONSE:
            return self._trade_response(s, seat, by_type)
        if s.phase == Phase.TRADE_CONFIRM:
            return self._trade_confirm(s, seat, by_type)
        return self._main(s, seat, by_type)

    def _main(self, s: GameState, seat: int, by_type: dict[int, list[Action]]) -> Action:
        goal = self.plan(s, seat)
        owned = _production(s, seat)
        order = sorted(self.style.goal_values, key=lambda g: -self.style.goal_values[g])
        # Buy the goal, or anything ranked above it; lower-ranked purchases only from surplus.
        for candidate in order:
            action = self._purchase(s, seat, by_type, candidate, owned)
            if action is None:
                continue
            ranked_higher = self.style.goal_values[candidate] >= self.style.goal_values[goal]
            if (
                candidate == goal
                or ranked_higher
                or self._keeps_reserve(s, seat, GOAL_COSTS[candidate])
            ):
                return action
        card = self._dev_play(s, seat, by_type, goal)
        if card is not None:
            return card
        offer = self._domestic_offer(s, seat, by_type, goal)
        if offer is not None:
            return offer
        trade = self._maritime(s, seat, by_type.get(_T.MARITIME_TRADE, []), goal)
        return trade or by_type[_T.END_TURN][0]

    def _road_useful(self, s: GameState, seat: int) -> bool:
        return (
            (not settlement_corners(s, seat) and s.settlements_left[seat] > 0)
            or (self.style.longest_road and self._road_race(s, seat))
            or (self.style.contest > 0 and self._race_target(s, seat))
        )

    def _purchase(self, s, seat, by_type, goal: str, owned) -> Action | None:
        if goal == "city" and _T.BUILD_CITY in by_type:
            return max(
                by_type[_T.BUILD_CITY],
                key=lambda a: (self.corner_value(s, a.corner, (), seat), a.corner),
            )
        if goal == "settlement" and _T.BUILD_SETTLEMENT in by_type:
            # contested sites first: an uncontested one can wait
            scores = {c: score for score, c, _, _ in self.site_targets(s, seat)}
            return max(
                by_type[_T.BUILD_SETTLEMENT],
                key=lambda a: (
                    scores.get(a.corner, self.corner_value(s, a.corner, owned, seat)),
                    -a.corner,
                ),
            )
        if goal == "road" and _T.BUILD_ROAD in by_type and self._road_useful(s, seat):
            road = self._best_road(s, seat, by_type[_T.BUILD_ROAD])
            if (
                self._road_score(s, seat, road.edge) > 0
                or self.style.longest_road
                or self._race_target(s, seat)
            ):
                return road
        if goal == "dev" and _T.BUY_DEV_CARD in by_type:
            return by_type[_T.BUY_DEV_CARD][0]
        return None

    # ------------------------------------------------------------------ cards

    def _dev_play(self, s, seat, by_type, goal: str) -> Action | None:
        knight = self._knight(s, seat, by_type, before_roll=False)
        if knight is not None:
            return knight
        cost = GOAL_COSTS[goal]
        hand = s.hands[seat]
        deficit = [max(0, cost[r] - hand[r]) for r in range(NUM_RESOURCES)]
        for a in by_type.get(_T.PLAY_DEV_CARD, []):
            if (
                a.dev == DevCard.ROAD_BUILDING
                and (goal in ("road", "settlement") or self.style.longest_road)
                and (not settlement_corners(s, seat) or self.style.longest_road)
            ):
                return a
        plenty = [
            a
            for a in by_type.get(_T.PLAY_DEV_CARD, [])
            if a.dev == DevCard.YEAR_OF_PLENTY
            and deficit[a.resource] > 0
            and deficit[a.resource2] > (1 if a.resource == a.resource2 else 0)
        ]
        if plenty:
            rates = _production(s, seat)  # least produced first: the rest will be rolled
            return max(
                plenty,
                key=lambda a: (
                    deficit[a.resource] + deficit[a.resource2],
                    -(rates[a.resource] + rates[a.resource2]),
                    -a.resource,
                ),
            )
        monopolies = [a for a in by_type.get(_T.PLAY_DEV_CARD, []) if a.dev == DevCard.MONOPOLY]
        if monopolies:
            best, take = None, 0.0
            for a in monopolies:
                expected = self._expected_holdings(s, seat, a.resource)
                useful = deficit[a.resource] > 0 or trade_ratios(s, seat)[a.resource] <= 2
                if useful and expected > take:
                    best, take = a, expected
            if best is not None and take >= 3.0:
                return best
        return None

    def _expected_holdings(self, s: GameState, seat: int, resource: int) -> float:
        """Public estimate of the opponents' cards of `resource`: hand size split by their
        production shares (hands themselves are hidden)."""
        total = 0.0
        for p in range(NUM_PLAYERS):
            if p == seat:
                continue
            rates = _production(s, p)
            share = rates[resource] / sum(rates) if sum(rates) > 0 else 0.2
            total += s.hand_size(p) * share
        return total

    def _knight(self, s, seat, by_type, before_roll: bool) -> Action | None:
        knights = [a for a in by_type.get(_T.PLAY_DEV_CARD, []) if a.dev == DevCard.KNIGHT]
        if not knights:
            return None
        blocked = any(s.corner_owner[c] == seat for c in TILE_CORNERS[s.robber_tile])
        if blocked:
            return knights[0]
        played = s.dev_played[seat][DevCard.KNIGHT]
        holder = s.largest_army_owner
        rival = max(
            (s.dev_played[p][DevCard.KNIGHT] for p in range(NUM_PLAYERS) if p != seat), default=0
        )
        racing = holder != seat and played + 1 >= max(3, rival + (1 if holder >= 0 else 0))
        if racing and self.style.knight_eagerness >= 0.2:
            return knights[0]
        if self.style.knight_eagerness >= 1.0 and before_roll:
            return knights[0]
        return None

    # ------------------------------------------------------------------ trade

    def _maritime(self, s, seat, trades: list[Action], goal: str) -> Action | None:
        toward = self._maritime_toward(s, seat, trades, goal)
        if toward is not None or s.hand_size(seat) <= s.config.discard_limit:
            return toward
        # Above the discard limit with nothing to buy: a bank trade that raises the hand's
        # value (robber risk included), e.g. by getting under the limit.
        ratios, hand = trade_ratios(s, seat), s.hands[seat]
        now = self.utility(s, seat, hand)
        best, best_gain = None, TRADE_MARGIN
        for a in trades:
            after = list(hand)
            after[a.resource] -= ratios[a.resource]
            after[a.resource2] += 1
            gain = self.utility(s, seat, after) - now
            if gain > best_gain:
                best, best_gain = a, gain
        return best

    def _maritime_toward(self, s, seat, trades: list[Action], goal: str) -> Action | None:
        hand, ratios, cost = s.hands[seat], trade_ratios(s, seat), GOAL_COSTS[goal]
        useful = [
            a
            for a in trades
            if hand[a.resource2] < cost[a.resource2]
            and hand[a.resource] - ratios[a.resource] >= cost[a.resource]
        ]
        return max(
            useful,
            key=lambda a: (
                hand[a.resource] - cost[a.resource],
                cost[a.resource2] - hand[a.resource2],
                -a.resource,
            ),
            default=None,
        )

    def _domestic_offer(self, s, seat, by_type, goal: str) -> Action | None:
        """An offer (or, answering, a counteroffer) of surplus toward the goal."""
        if _T.PROPOSE_TRADE not in by_type:
            return None
        made = self._own_offers(seat)
        if s.phase == Phase.MAIN:
            if s.trade_proposals_this_turn >= self.max_offers:
                return None
            if s.trade_proposals_this_turn and self.demand_aware:
                wants, holds = self._demand(s, seat, partners=self._partners(s, seat))
                return self._demand_offer(s, seat, goal, wants, holds, made) or self._plain_offer(
                    s, seat, goal, made, alternative=True
                )
        return self._plain_offer(s, seat, goal, made)

    def _plain_offer(
        self,
        s,
        seat,
        goal: str,
        made: list[TradeOffer],
        alternative: bool = False,
        partner: int | None = None,
    ) -> Action | None:
        hand, cost = s.hands[seat], GOAL_COSTS[goal]
        needs = [r for r in range(NUM_RESOURCES) if hand[r] < cost[r]]
        spare = sorted(
            (r for r in range(NUM_RESOURCES) if hand[r] > cost[r]),
            key=lambda r: (cost[r] - hand[r], r),
        )
        pairs = [(g, n) for g in spare for n in needs] if alternative else [(spare, needs)]
        for pair in pairs:
            if alternative:
                g, n = pair
            elif not needs or not spare:
                return None
            else:
                g, n = spare[0], needs[0]
            generous = (
                self.multi_card_offers
                and hand[g] - cost[g] >= 3
                and s.config.max_trade_cards_per_side != 1
            )
            for count in (2, 1) if generous else (1,):  # generous when well stocked
                give, receive = [0] * NUM_RESOURCES, [0] * NUM_RESOURCES
                give[g], receive[n] = count, 1
                action = Action(_T.PROPOSE_TRADE, trade=TradeOffer(tuple(give), tuple(receive)))
                if (
                    action.trade not in made
                    and self._trade_ok(s, seat, give, receive, partner)
                    and legal_trade_offer(s, action)
                ):
                    return action
        return None

    # ------------------------------------------------------------------ demand-aware trading

    def _partners(self, s: GameState, seat: int) -> list[int]:
        return [q for q in range(NUM_PLAYERS) if q != seat and not self._leader_threat(s, q)]

    def _own_offers(self, seat: int) -> list[TradeOffer]:
        """Terms this seat proposed in the current turn (offers and counteroffers)."""
        out: list[TradeOffer] = []
        if self._game is None:
            return out
        for step in reversed(self._game.history):
            if step.action.type == _T.END_TURN:
                break
            if step.player == seat and step.action.type == _T.PROPOSE_TRADE:
                out.append(step.action.trade)
        return out

    def _demand(
        self, s: GameState, seat: int, partners: Sequence[int]
    ) -> tuple[list[int], list[int]]:
        """Cards `partners` asked for (wants) and offered (holds) in public offers and
        counteroffers since this seat's previous turn ended, the current negotiation included."""
        wants, holds = [0] * NUM_RESOURCES, [0] * NUM_RESOURCES
        if self._game is None:
            return wants, holds
        for step in reversed(self._game.history):
            action = step.action
            if action.type == _T.END_TURN and step.player == seat:
                break
            if action.type == _T.PROPOSE_TRADE and step.player in partners:
                for r in range(NUM_RESOURCES):
                    wants[r] += action.trade.receive[r]
                    holds[r] += action.trade.give[r]
        return wants, holds

    def _demand_offer(
        self, s, seat, goal: str, wants, holds, made: list[TradeOffer], partner: int | None = None
    ) -> Action | None:
        """Give one surplus card the partners want; ask two cards toward the goal (preferring
        ones they showed they hold), else one. None if no wanted card is surplus."""
        hand, cost = s.hands[seat], GOAL_COSTS[goal]
        keep = self.reserved(s, seat, goal)
        deficit = [max(0, cost[r] - hand[r]) for r in range(NUM_RESOURCES)]
        givable = sorted(
            (r for r in range(NUM_RESOURCES) if wants[r] and hand[r] - keep[r] > 0),
            key=lambda r: (-wants[r], r),
        )
        cap = s.config.max_trade_cards_per_side
        for g in givable:
            needs = sorted(
                (r for r in range(NUM_RESOURCES) if deficit[r] and r != g),
                key=lambda r: (-holds[r], -deficit[r], r),
            )
            if not needs:
                continue
            asks = []
            if self.multi_card_offers and cap != 1:
                first = needs[0]
                second = first if deficit[first] >= 2 else (needs[1] if len(needs) > 1 else None)
                if second is not None:
                    asks.append((first, second))
            asks.extend((n,) for n in needs)
            for ask in asks:
                give, receive = [0] * NUM_RESOURCES, [0] * NUM_RESOURCES
                give[g] = 1
                for r in ask:
                    receive[r] += 1
                action = Action(_T.PROPOSE_TRADE, trade=TradeOffer(tuple(give), tuple(receive)))
                if (
                    action.trade not in made
                    and self._trade_ok(s, seat, give, receive, partner)
                    and legal_trade_offer(s, action)
                ):
                    return action
        return None

    # ------------------------------------------------------------------ trade valuation

    def hand_value(
        self, s: GameState, seat: int, hand: Sequence[float], feasible: dict[str, float]
    ) -> float:
        """Best goal score of `hand` over every feasible goal, plus a premium for cards of
        resources the seat produces little of."""
        goal = max(
            (v / (1.0 + self._rounds(s, seat, GOAL_COSTS[g], hand)) for g, v in feasible.items()),
            default=0.0,
        )
        rates, weights = _production(s, seat), self.style.resource_weights
        scarce = sum(
            min(hand[r], 3) * weights[r] / (1.0 + 3.0 * rates[r]) for r in range(NUM_RESOURCES)
        )
        return goal + SCARCITY_WEIGHT * scarce

    @staticmethod
    def _rolls_until_turn(s: GameState, seat: int) -> int:
        """Dice rolls before `seat` can spend again, its own included."""
        return NUM_PLAYERS if seat == s.current_player else (seat - s.current_player) % NUM_PLAYERS

    def robber_risk(
        self, s: GameState, seat: int, hand: Sequence[float], feasible: dict[str, float]
    ) -> float:
        """Expected value lost to discarding on a 7 before the seat's next turn (it discards
        the cards whose loss costs least)."""
        size = int(sum(hand))
        if size <= s.config.discard_limit:
            return 0.0
        kept = list(hand)
        for _ in range(size // 2):
            options = [r for r in range(NUM_RESOURCES) if kept[r] >= 1]
            if not options:
                break

            def after(r: int) -> float:
                trial = list(kept)
                trial[r] -= 1
                return self.hand_value(s, seat, trial, feasible)

            kept[max(options, key=lambda r: (after(r), -r))] -= 1
        loss = self.hand_value(s, seat, hand, feasible) - self.hand_value(s, seat, kept, feasible)
        return (1.0 - (5 / 6) ** self._rolls_until_turn(s, seat)) * loss

    def utility(self, s: GameState, seat: int, hand: Sequence[float]) -> float:
        """Value of `hand` in `seat` (scored as if this bot played that seat)."""
        feasible = self._feasible(s, seat)
        return self.hand_value(s, seat, hand, feasible) - self.robber_risk(s, seat, hand, feasible)

    def estimated_hand(self, s: GameState, seat: int, other: int) -> list[float]:
        """Public estimate of `other`'s cards: its hand size split by its production shares,
        at least what it offered in public since this seat's previous turn."""
        size, rates = s.hand_size(other), _production(s, other)
        total = sum(rates)
        est = [
            size * (rates[r] / total if total else 1 / NUM_RESOURCES) for r in range(NUM_RESOURCES)
        ]
        _, shown = self._demand(s, seat, partners=[other])
        for r in range(NUM_RESOURCES):
            est[r] = max(est[r], min(shown[r], size))
        scale = size / sum(est) if sum(est) > size else 1.0
        return [x * scale for x in est]

    @staticmethod
    def strength(s: GameState, seat: int) -> float:
        """Long-term strength from public information: points plus production (the player
        with the most points is not always the one winning)."""
        return victory_points(s, seat, include_hidden=False) + STRENGTH_PRODUCTION * sum(
            _production(s, seat)
        )

    def _threat(self, s: GameState, seat: int, other: int) -> float:
        """Weight of a rival's gains: 1 when as strong as this seat, more when stronger."""
        lead = self.strength(s, other) - self.strength(s, seat)
        return min(3.0, max(0.25, 1.0 + lead / 2))

    def trade_value(
        self, s: GameState, seat: int, give, receive, partner: int | None = None
    ) -> float | None:
        """Net value of a domestic trade (from this seat's side): own gain minus the partner's
        estimated gain weighted by caution and threat; None when the bank or a port charges
        no more for the cards received (trade there instead and help no rival)."""
        ratios = trade_ratios(s, seat)
        if sum(give) >= min(ratios[r] for r in range(NUM_RESOURCES) if give[r]) * sum(receive):
            return None
        hand = s.hands[seat]
        after = [hand[r] - give[r] + receive[r] for r in range(NUM_RESOURCES)]
        gain = self.utility(s, seat, after) - self.utility(s, seat, hand)
        if partner is not None and self.style.caution:
            theirs = self.estimated_hand(s, seat, partner)
            then = [max(0.0, theirs[r] + give[r] - receive[r]) for r in range(NUM_RESOURCES)]
            helped = self.utility(s, partner, then) - self.utility(s, partner, theirs)
            gain -= self.style.caution * self._threat(s, seat, partner) * max(0.0, helped)
        return gain

    def _trade_ok(self, s, seat, give, receive, partner: int | None = None) -> bool:
        value = self.trade_value(s, seat, give, receive, partner)
        return value is not None and value > TRADE_MARGIN

    def _leader_threat(self, s: GameState, other: int) -> bool:
        return victory_points(s, other, include_hidden=False) >= s.config.vp_to_win - 2

    def _trade_response(self, s, seat, by_type) -> Action:
        goal = self.plan(s, seat) if s.phase == Phase.MAIN else (self.goal or "dev")
        if _T.ACCEPT_TRADE in by_type and not self._leader_threat(s, s.current_player):
            offer = s.pending_trade
            assert offer is not None
            # accepting gives what the proposer asks for and gets what it gives
            if self._trade_ok(s, seat, offer.receive, offer.give, s.current_player):
                return by_type[_T.ACCEPT_TRADE][0]
        counter = None
        if not self._leader_threat(s, s.current_player) and _T.PROPOSE_TRADE in by_type:
            made = self._own_offers(seat)
            if self.demand_aware:
                # what the proposer wants now and has asked for recently, and what it holds
                wants, holds = self._demand(s, seat, partners=[s.current_player])
                counter = self._demand_offer(
                    s, seat, goal, wants, holds, made, partner=s.current_player
                )
            counter = counter or self._plain_offer(s, seat, goal, made, partner=s.current_player)
        return counter or by_type[_T.REJECT_TRADE][0]

    def _trade_confirm(self, s, seat, by_type) -> Action:
        best, best_value = by_type[_T.CANCEL_TRADE][0], TRADE_MARGIN
        for action in by_type.get(_T.CONFIRM_TRADE, ()):
            if self._leader_threat(s, action.player):
                continue
            counter = s.trade_counteroffers[action.player]
            if counter is None:
                assert s.pending_trade is not None
                give, receive = s.pending_trade
            else:
                give, receive = counter.receive, counter.give
            value = self.trade_value(s, seat, give, receive, action.player)
            if value is not None and value > best_value:
                best, best_value = action, value
        return best

    # ------------------------------------------------------------------ robber and discards

    def _discard(self, s, seat, discards: list[Action]) -> Action:
        hand = s.hands[seat]
        keep = self.reserved(s, seat)
        weights = self.style.resource_weights

        def key(a: Action) -> tuple:
            surplus = hand[a.resource] - keep[a.resource]
            return (surplus > 0, surplus, -weights[a.resource], -a.resource)

        return max(discards, key=key)

    def _robber(self, s, seat, moves: list[Action]) -> Action:
        public_vp = [self.strength(s, p) for p in range(NUM_PLAYERS)]  # strongest first

        def harm(a: Action) -> tuple:
            score = 0.0
            for c in TILE_CORNERS[a.tile]:
                owner = s.corner_owner[c]
                if owner == seat:
                    score -= 10.0
                elif owner >= 0:
                    score += s.corner_building[c] * (1 + public_vp[owner])
            pips = PIPS.get(s.board.tile_number[a.tile], 0)
            victim = public_vp[a.player] + s.hand_size(a.player) / 8 if a.player >= 0 else 0.0
            return (score * pips + victim, -a.tile, a.player)

        return max(moves, key=harm)


class CityHeuristic(StrategicHeuristic):
    def __init__(self) -> None:
        super().__init__("city")


class ExpansionHeuristic(StrategicHeuristic):
    def __init__(self) -> None:
        super().__init__("expansion")


class DevCardHeuristic(StrategicHeuristic):
    def __init__(self) -> None:
        super().__init__("devcard")


class ContestHeuristic(StrategicHeuristic):
    def __init__(self) -> None:
        super().__init__("contest")
