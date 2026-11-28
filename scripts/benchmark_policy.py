"""Benchmark one trained checkpoint against CARLA's standard opponent suite, in parallel.

This is the evaluation protocol of docs/benchmarks/README.md ("Benchmarking a trained model").
The policy takes one seat and three copies of one opponent take the others. Every board is
played with the policy in all four seats, under the checkpoint's own rules (trading on or off,
as it was trained). Opponents:

- heuristic: CARLA's rule-based bot, as a sanity reference;
- jsettlers-fast-native, jsettlers-smart-native: the JSettlers ports, the main benchmark;
- native-f-upstream, native-ab2-upstream: the Catanatron ports, a second family of bots;
- jsettlers-fast-guarded, jsettlers-smart-guarded, for checkpoints trained with domestic
  trading only: ports that are harder to farm for trades. A policy that beats the plain ports
  much more often than the guarded ones is farming trades, not out-playing them; the summary
  reports that gap with a paired, board-clustered interval.

Games are split by (opponent, board) across processes; greedy play makes the result
independent of the split. Every game is journaled (games.jsonl), so an interrupted run resumes
where it stopped. Use the same --seed and --boards for every model you compare: their games are
then paired by board and seat. The seed must differ from the training validation seed.

Example (about two hours on 16 cores for a trading checkpoint at 160 boards):
    python scripts/benchmark_policy.py runs/<run>/latest.pt --boards 160 --seed 20000
    python scripts/benchmark_policy.py runs/<run>/latest.pt --boards 20 --opponents heuristic
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

CORE = (
    "heuristic",
    "jsettlers-fast-native",
    "jsettlers-smart-native",
    "native-f-upstream",
    "native-ab2-upstream",
)
TRADING = ("jsettlers-fast-guarded", "jsettlers-smart-guarded")
GAPS = (("jsettlers-fast-native", "jsettlers-fast-guarded"),)
GAPS += (("jsettlers-smart-native", "jsettlers-smart-guarded"),)
_LOADED = {}


def _load(checkpoint):
    """Policy and config, once per worker process."""
    if checkpoint not in _LOADED:
        import torch

        from carla.config.loader import from_dict
        from carla.config.schema import ExperimentConfig
        from carla.models.factory import build_policy

        torch.set_num_threads(1)
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = from_dict(ExperimentConfig, data["config"])
        policy = build_policy(config.model)
        policy.load_state_dict(data["policy"])
        _LOADED[checkpoint] = policy, config
    return _LOADED[checkpoint]


def play_board(checkpoint, opponent, board, seed):
    from carla.rl.evaluate import evaluate_policy

    started = time.perf_counter()
    try:
        policy, config = _load(checkpoint)
        result = evaluate_policy(
            policy, config, opponent=opponent, boards=1, seed=seed, first_board=board
        )
        rows = [{**r, "failure": None} for r in result.records]
    except Exception as error:  # recorded, never replaced silently
        rows = [
            {"opponent": opponent, "board": board, "seat": s, "failure": repr(error)}
            for s in range(4)
        ]
    seconds = round((time.perf_counter() - started) / 4, 3)
    return [{**r, "seconds": seconds} for r in rows]


def wilson(wins, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p, d = wins / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half / d, centre + half / d)


def board_bootstrap(by_board, rng, draws=2000):
    boards = sorted(by_board)
    values = []
    for _ in range(draws):
        sample = [x for b in (rng.choice(boards) for _ in boards) for x in by_board[b]]
        values.append(sum(sample) / len(sample))
    values.sort()
    return values[int(0.025 * draws)], values[int(0.975 * draws) - 1]


def summarize(rows, seed=0):
    rng = random.Random(seed)
    latest = {}
    for r in rows:
        latest[(r["opponent"], r["board"], r["seat"])] = r
    by_opponent = {}
    for r in latest.values():
        by_opponent.setdefault(r["opponent"], []).append(r)
    report = {"opponents": {}, "trade_farming_gaps": {}}
    games = {}
    for opponent, group in by_opponent.items():
        done = [r for r in group if r["failure"] is None]
        wins = sum(r["outcome"] == "win" for r in done)
        boards = {}
        for r in done:
            boards.setdefault(r["board"], []).append(float(r["outcome"] == "win"))
        games[opponent] = {(r["board"], r["seat"]): r for r in done}
        report["opponents"][opponent] = {
            "games": len(done),
            "failures": len(group) - len(done),
            "truncated": sum(r["outcome"] == "truncated" for r in done),
            "wins": wins,
            "win_rate": wins / len(done) if done else None,
            "wilson_ci95": wilson(wins, len(done)),
            "board_bootstrap_ci95": board_bootstrap(boards, rng) if boards else None,
            "mean_vp": sum(r["victory_points"] for r in done) / len(done) if done else None,
        }
    for plain, guarded in GAPS:
        if plain not in games or guarded not in games:
            continue
        common = sorted(set(games[plain]) & set(games[guarded]))
        diffs = {}
        for key in common:
            d = float(games[plain][key]["outcome"] == "win")
            d -= float(games[guarded][key]["outcome"] == "win")
            diffs.setdefault(key[0], []).append(d)
        if diffs:
            report["trade_farming_gaps"][f"{plain} minus {guarded}"] = {
                "paired_games": len(common),
                "difference": sum(sum(v) for v in diffs.values()) / len(common),
                "board_bootstrap_ci95": board_bootstrap(diffs, rng),
            }
    return report


def table(report):
    lines = [
        "| Opponent | Games | Win rate | 95% CI (boards) | Mean VP | Truncated | Failures |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for name in (*CORE, *TRADING, *sorted(set(report["opponents"]) - {*CORE, *TRADING})):
        o = report["opponents"].get(name)
        if o is None or not o["games"]:
            continue
        low, high = o["board_bootstrap_ci95"]
        lines.append(
            f"| {name} | {o['games']} | {o['win_rate']:.3f} | [{low:.3f}, {high:.3f}] | "
            f"{o['mean_vp']:.2f} | {o['truncated']} | {o['failures']} |"
        )
    if report["trade_farming_gaps"]:
        lines += [
            "",
            "| Trade-farming gap (plain minus guarded) | Paired games | Difference (95% CI) |",
            "| --- | ---: | --- |",
        ]
        for name, g in report["trade_farming_gaps"].items():
            low, high = g["board_bootstrap_ci95"]
            lines.append(
                f"| {name} | {g['paired_games']} | {g['difference']:+.3f} "
                f"[{low:+.3f}, {high:+.3f}] |"
            )
    lines += [
        "",
        "0.25 is parity in a four-player game. The CARLA heuristic's own rates are in "
        "docs/benchmarks/README.md.",
    ]
    return "\n".join(lines) + "\n"


def main():
    from carla.utils.seeding import fixed_hash_seed

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--boards", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20_000, help="test boards; not the val seed")
    parser.add_argument("--opponents", nargs="+", help="default: the suite for this checkpoint")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--output", type=Path, help="default: <run>/benchmark-seed<seed>")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    import torch

    from carla.config.loader import from_dict
    from carla.config.schema import ExperimentConfig

    checkpoint = args.checkpoint.resolve()
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = from_dict(ExperimentConfig, data["config"])
    if config.eval.every_env_steps and args.seed == config.eval.seed:
        parser.error(f"--seed {args.seed} is this run's validation seed; use test boards")
    trading = config.engine.allow_domestic_trade
    opponents = args.opponents or [*CORE, *(TRADING if trading else ())]
    run = checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else checkpoint.parent
    output = args.output or run / f"benchmark-seed{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    journal = output / "games.jsonl"
    rows = [json.loads(line) for line in journal.open(encoding="utf-8")] if journal.exists() else []

    if not args.analyze_only:
        from carla.eval.provenance import archive_sources

        manifest = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "domestic_trading": trading,
            "boards": args.boards,
            "seed": args.seed,
            "opponents": opponents,
            "mode": "greedy",
            "python_hash_seed": fixed_hash_seed(),
            **archive_sources(output),
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        done = {(r["opponent"], r["board"]) for r in rows if r["failure"] is None}
        # Slow opponents first, so the pool is not left waiting on them at the end.
        jobs = [
            (o, b)
            for o in sorted(opponents, key=lambda o: ("smart" not in o, "ab2" not in o))
            for b in range(args.boards)
            if (o, b) not in done
        ]
        print(f"{len(jobs)} boards to play ({len(done)} journaled) in {output}", flush=True)
        started = time.time()
        with ProcessPoolExecutor(args.workers) as pool, journal.open("a", encoding="utf-8") as out:
            futures = [pool.submit(play_board, str(checkpoint), o, b, args.seed) for o, b in jobs]
            for count, future in enumerate(as_completed(futures), 1):
                for row in future.result():
                    rows.append(row)
                    out.write(json.dumps(row) + "\n")
                out.flush()
                if count % 20 == 0 or count == len(jobs):
                    rate = count / max(time.time() - started, 1e-9)
                    left = (len(jobs) - count) / rate / 60
                    print(f"{count}/{len(jobs)} boards, ~{left:.0f} min left", flush=True)

    report = summarize([r for r in rows if r["opponent"] in opponents])
    report["checkpoint"], report["seed"], report["boards"] = str(checkpoint), args.seed, args.boards
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "summary.md").write_text(table(report), encoding="utf-8")
    print(table(report))


if __name__ == "__main__":
    from carla.utils.seeding import rerun_with_fixed_hash_seed

    rerun_with_fixed_hash_seed()  # Catanatron ports depend on string hashing.
    main()
