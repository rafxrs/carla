"""How well a seat's roads are used: on its longest trail, connecting its buildings, or wasted.

A road is *useful* when it lies on one longest trail (the longest-road length) or on a path
between two of the seat's buildings (or leads to one). Wasted roads are the rest: branches and
stubs that reach no building and do not count for longest road. Rival buildings cut trails as
in the longest-road rule.
"""

from collections import defaultdict

from carla.engine.state import GameState
from carla.engine.topology import CORNER_LINKS, EDGE_CORNERS


def longest_trail(s: GameState, seat: int) -> set[int]:
    """Edges of one longest trail of `seat` (no edge twice, cut at rival buildings)."""
    own = [e for e, owner in enumerate(s.edge_owner) if owner == seat]
    best: tuple[int, ...] = ()

    def walk(corner: int, used: tuple[int, ...]) -> None:
        nonlocal best
        if len(used) > len(best):
            best = used
        owner = s.corner_owner[corner]
        if used and owner >= 0 and owner != seat:
            return
        for edge, far in CORNER_LINKS[corner]:
            if s.edge_owner[edge] == seat and edge not in used:
                walk(far, (*used, edge))

    for corner in sorted({c for e in own for c in EDGE_CORNERS[e]}):
        walk(corner, ())
        if len(best) == len(own):
            break
    return set(best)


def connecting_roads(s: GameState, seat: int) -> set[int]:
    """Roads left after repeatedly pruning road ends that hold none of the seat's buildings:
    those lying on paths between its buildings (and loops among them)."""
    roads = {e for e, owner in enumerate(s.edge_owner) if owner == seat}
    while True:
        degree: dict[int, list[int]] = defaultdict(list)
        for e in roads:
            for c in EDGE_CORNERS[e]:
                degree[c].append(e)
        stubs = {es[0] for c, es in degree.items() if len(es) == 1 and s.corner_owner[c] != seat}
        if not stubs:
            return roads
        roads -= stubs


def road_usage(s: GameState, seat: int) -> dict[str, float]:
    """Counts of the seat's roads: total, on its longest trail, connecting, useful, wasted."""
    roads = {e for e, owner in enumerate(s.edge_owner) if owner == seat}
    trail, connecting = longest_trail(s, seat), connecting_roads(s, seat)
    useful = trail | connecting
    return {
        "roads": len(roads),
        "trail": len(trail),
        "connecting": len(connecting),
        "useful": len(useful),
        "wasted": len(roads - useful),
    }
