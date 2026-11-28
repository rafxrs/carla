"""The benchmark pipeline: summaries, the trade-farming gap, and a split run end to end."""

import pytest
from scripts.benchmark_policy import play_board, summarize


def _row(opponent, board, seat, outcome):
    return {
        "opponent": opponent,
        "board": board,
        "seat": seat,
        "outcome": outcome,
        "victory_points": 10 if outcome == "win" else 5,
        "failure": None,
    }


def test_trade_farming_gap_pairs_games_by_board_and_seat():
    rows = []
    for board in range(4):
        for seat in range(4):
            rows.append(_row("jsettlers-smart-native", board, seat, "win" if seat < 2 else "loss"))
            rows.append(_row("jsettlers-smart-guarded", board, seat, "win" if seat < 1 else "loss"))
    rows.append({**_row("jsettlers-smart-native", 0, 0, "loss"), "failure": "boom"})
    report = summarize(rows)
    plain = report["opponents"]["jsettlers-smart-native"]
    # A later journal row for the same game replaces the earlier one.
    assert (plain["games"], plain["failures"], plain["wins"]) == (15, 1, 7)
    assert report["opponents"]["jsettlers-smart-guarded"]["win_rate"] == 0.25
    gap = report["trade_farming_gaps"]["jsettlers-smart-native minus jsettlers-smart-guarded"]
    assert gap["paired_games"] == 15
    assert gap["difference"] == pytest.approx((7 - 3) / 15)


def test_split_boards_reproduce_a_serial_evaluation(tmp_path):
    import torch

    from carla.config.loader import to_dict
    from carla.models.factory import build_policy
    from carla.rl.evaluate import evaluate_policy
    from tests.rl.test_experiments import tiny_config

    cfg = tiny_config(tmp_path)
    policy = build_policy(cfg.model)
    checkpoint = tmp_path / "latest.pt"
    torch.save({"config": to_dict(cfg), "policy": policy.state_dict()}, checkpoint)
    serial = evaluate_policy(policy, cfg, opponent="random", boards=2, seed=20000).records
    split = play_board(str(checkpoint), "random", 1, 20000)
    assert [{k: r[k] for k in serial[0]} for r in split] == serial[4:]
