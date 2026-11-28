"""How trades between one agent and three JSettlers ports go, per confirm rule and trade guard.

Seats the agent (default the CARLA heuristic) against three copies of a JSettlers port on CARLA's
referee with domestic trading on, every board in all four seats, and counts per game: the agent's
proposals and counteroffers, how often the ports accept its proposals, how often a port confirms
one of its counteroffers, and the trades it completes. This is the mechanism behind the
trading-on rows of docs/benchmarks/README.md: with counteroffers="first" (the original adapter)
a port confirms counteroffers it never evaluated.

Example:
    python scripts/jsettlers_trade_diagnostics.py --strategy smart --boards 20 \\
        --variants first consider guarded --output outputs/benchmarks/trade-diagnostics.json
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

VARIANTS = {
    "first": {"compatibility": "java-adapter", "counteroffers": "first"},
    "consider": {"compatibility": "java-adapter", "counteroffers": "consider"},
    "guarded": {
        "compatibility": "java-adapter",
        "counteroffers": "consider",
        "trade_guard": "relative",
    },
}


class NoPlayerTrades:
    """Wraps an agent so it never proposes, accepts or counters a trade with a player (bank and
    port trades stay). Separates what the agent gains by trading from what the bots' trades among
    themselves change.

    Only for agents that choose from the `legal` list they are given (the heuristic and other
    rule-based bots). A PPO policy decodes from the game's own masks, so it would still propose;
    that raises instead of silently trading. For a policy, compare checkpoints trained with
    and without `engine.allow_domestic_trade`."""

    def __init__(self, agent):
        self.agent, self.name = agent, f"{agent.name}-no-player-trades"

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def act(self, game, seat, legal):
        from carla.engine.actions import ActionType as T
        from carla.engine.state import Phase

        if game.state.phase == Phase.TRADE_RESPONSE:
            return next(a for a in legal if a.type == T.REJECT_TRADE)
        opening = (T.PROPOSE_TRADE, T.INVITE_TRADE)
        action = self.agent.act(game, seat, [a for a in legal if a.type not in opening])
        if action.type in opening:
            raise ValueError(
                f"{self.agent.name} ignores the legal list it is given, so --agent-trades off "
                "cannot stop it trading; compare checkpoints trained without trading instead"
            )
        return action


def play(job):
    from carla.agents.api import AgentSpec
    from carla.agents.registry import make_agent
    from carla.engine.actions import ActionType as T
    from carla.engine.config import EngineConfig
    from carla.engine.events import EventKind as K
    from carla.engine.game import Game
    from carla.engine.state import Phase
    from carla.utils.seeding import derive_seed

    variant, strategy, agent, agent_trades, board, seat, seed, max_turns = job
    game_seed = derive_seed(seed, "trade-diagnostics", board)
    bots = [
        make_agent(AgentSpec(f"jsettlers-{strategy}-native", VARIANTS[variant])) for _ in range(3)
    ]
    hero = make_agent(agent) if agent_trades else NoPlayerTrades(make_agent(agent))
    agents = [*bots[:seat], hero, *bots[seat:]]
    game = Game(EngineConfig(max_turns=max_turns, allow_domestic_trade=True), game_seed)
    c = Counter()
    for s, a in enumerate(agents):
        a.reset(game, s, derive_seed(game_seed, "seat", s))
    try:
        while not game.is_over:
            p = game.decision_player
            action = agents[p].act(game, p, game.legal_actions())
            if action.type == T.INVITE_TRADE and p == seat:
                c["invitations"] += 1
            if action.type == T.PROPOSE_TRADE and p == seat:
                responding = game.state.phase == Phase.TRADE_RESPONSE
                c["counteroffers" if responding else "proposals"] += 1
            if action.type == T.CONFIRM_TRADE and action.player == seat:
                countered = game.state.trade_counteroffers[seat] is not None
                c["bot_confirms_counter" if countered else "bot_confirms_acceptance"] += 1
            events = game.step(action)
            for e in events:
                if e.kind == K.TRADE_RESPONDED and e.target == seat and e.value == 1:
                    c["bot_accepts"] += 1
                elif e.kind == K.TRADE_EXECUTED and seat in (e.player, e.target):
                    c["trades"] += 1
            for o, a in enumerate(agents):
                a.observe(tuple(e.visible_to(o) for e in events), game.num_steps)
    finally:
        for a in agents:
            a.close()
    c["games"], c["wins"] = 1, int(game.winner == seat)
    return variant, c


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--strategy", choices=("fast", "smart"), default="smart")
    parser.add_argument("--agent", default="heuristic")
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--boards", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7_000_552)
    parser.add_argument("--max-turns", type=int, default=300)
    parser.add_argument(
        "--agent-trades",
        choices=("on", "off"),
        default="on",
        help="off: the agent never trades with players, the bots still trade among themselves",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    jobs = [
        (v, args.strategy, args.agent, args.agent_trades == "on", b, s, args.seed, args.max_turns)
        for b in range(args.boards)
        for s in range(4)
        for v in args.variants
    ]
    totals = {v: Counter() for v in args.variants}
    with ProcessPoolExecutor(args.workers) as pool:
        for variant, c in pool.map(play, jobs):
            totals[variant].update(c)
    report = {}
    print(
        "| Variant | Games | Win rate | Proposals | Bot acceptances | Counteroffers "
        "| Counteroffers confirmed | Trades |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for variant, c in totals.items():
        n = c["games"]
        row = {k: c[k] / n for k in c if k != "games"}
        report[variant] = {"games": n, "per_game": row, **VARIANTS[variant]}
        print(
            f"| {variant} | {n} | {c['wins'] / n:.3f} | {row.get('proposals', 0):.1f} | "
            f"{row.get('bot_accepts', 0):.1f} | {row.get('counteroffers', 0):.1f} | "
            f"{row.get('bot_confirms_counter', 0):.1f} | {row.get('trades', 0):.1f} |"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        meta = {k: v for k, v in vars(args).items() if k != "output"}
        args.output.write_text(json.dumps({"arguments": meta, "variants": report}, indent=2) + "\n")


if __name__ == "__main__":
    main()
