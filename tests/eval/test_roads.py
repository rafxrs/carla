from carla.engine.rules import longest_road_length
from carla.engine.topology import CORNER_LINKS
from carla.eval.roads import longest_trail, road_usage
from tests.engine.scenario import post_setup_game, put_road, put_settlement


def _path(start, length, avoid=()):
    path, seen, corner = [], {start, *avoid}, start
    for _ in range(length):
        edge, corner = next((e, c) for e, c in CORNER_LINKS[corner] if c not in seen)
        seen.add(corner)
        path.append((edge, corner))
    return path


def test_trail_connecting_and_wasted_roads():
    game = post_setup_game()
    put_settlement(game, 0, 0)
    trail = _path(0, 4)
    for e, _ in trail:
        put_road(game, 0, e)
    put_settlement(game, 0, trail[-1][1])  # a settlement at the end: all four connect
    # a one-road stub off the middle of the trail, leading nowhere
    middle = trail[1][1]
    stub = next(e for e, c in CORNER_LINKS[middle] if e not in {x for x, _ in trail})
    put_road(game, 0, stub)
    s = game.state
    usage = road_usage(s, 0)
    assert len(longest_trail(s, 0)) == longest_road_length(s, 0) == 4
    assert usage == {"roads": 5, "trail": 4, "connecting": 4, "useful": 4, "wasted": 1}


def test_a_trail_toward_no_building_is_useful_as_longest_road_only():
    game = post_setup_game()
    put_settlement(game, 0, 0)
    for e, _ in _path(0, 3):
        put_road(game, 0, e)
    usage = road_usage(game.state, 0)
    assert usage["trail"] == 3 and usage["connecting"] == 0 and usage["wasted"] == 0
