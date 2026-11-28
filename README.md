# CARLA - Catan Advanced Reinforcement Learning Agent

CARLA is a four-player Settlers of Catan reinforcement-learning project built on its own deterministic rules engine. Synchronous PPO trains MLP and GNN policies against bots or a league of the current policy, its snapshots and fixed checkpoints; the full model adds set attention, a GRU belief over opponents' cards, and a GRU decoder for multi-card trade offers. AlphaCat ([docs/alphacat.md](docs/alphacat.md)) adds an AlphaStar-style paradigm: an LSTM-core strategy network conditioned on a strategy statistic z, styled heuristic teachers, strategy selection, and a league with main agents and exploiters.

## Status

| Module    | Workstream | State                                                                                                                                                                                                                                                                                                             |
| --------- | ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `engine/` | engine     | Base rules, maritime trade, and domestic proposals, invitations, counteroffers, confirmation, configurable limits, snapshots, deterministic replay, and logs. Larger offers are validated when submitted. |
| `config/` | shared     | Typed dataclasses, YAML `extends`, dotted overrides, strict validation.                                                                                                                                                                                                                                 |
| `envs/`   | RL         | Factored action heads and masks, canonical multi-card offer tokens, public trade context, rewards and potential-based shaping (own VP, VP margin, production), self-play env, Gymnasium env with opponent seats the caller can play (`ExternalAgent`). |
| `agents/` | eval/bots  | Random and heuristic bots, including domestic proposals and counteroffers when enabled; city, expansion, development-card and contested-site teachers with coherent plans and card reservation (`heuristic_city`, `heuristic_expansion`, `heuristic_devcard`, `heuristic_contest`), one bot per `Style`, and perturbed copies that draw nearby styles every game (`heuristic_city~0.2`). Benchmark ports (Catanatron, JSettlers SMART/FAST). Trained checkpoints play as `ppo:<path>[@variant]` (greedy) or `ppo-sampled:<path>` agents in tournaments and the GUI. |
| `eval/`   | eval/bots  | Seeded tournaments with seat rotation and Wilson CIs, multi-process. Trade metrics, experiment CSV summaries, and learning/diagnostic plots. Behaviour profiles (what each agent builds) and robustness matrices (one agent against several tables, worst-case win rate). |
| `models/` | models     | MLP and board GNN policies, masked action heads, set attention, a GRU belief over opponents' hidden cards, and an optional GRU decoder for multi-card domestic offers. The strategy network: board GNN, seat transformer, LSTM core, z-conditioned pointer heads, a strategy selector and a privileged training critic. |
| `rl/`     | RL         | Synchronous MLP/GNN PPO with batched CPU rollout workers, resumable CSV logging/checkpoints, fixed-bot validation, gamma/lambda sweeps, and checkpoint tournaments. Behaviour cloning of the heuristic bot as a warm start, a KL pull toward a reference policy, gradient accumulation, and league opponents (current policy, snapshots, checkpoints, bots). Sequence BPTT, UPGO, strategy pseudo-rewards with their own critic, strategy-conditioned behaviour cloning (or cloning of a weighted teacher mix, `imitation.*`), and an AlphaStar-style league (main agents, main exploiters, league exploiters, PFSP over four-player tables). The semi-asynchronous worker remains a TODO. |
| `gui/`    | GUI        | Arcade play, watch, and replay modes. Click resource cards to build a trade, then send it to the bank or the other players; offers, answers and counteroffers show their cards. Player trading is on unless `--no-trading`. |

The domestic trade protocol, defaults, and extension points are documented in
[docs/domestic_trading.md](docs/domestic_trading.md). The neural trade path is documented in
[docs/trade_decoder.md](docs/trade_decoder.md).
For Gymnasium clients that check decoder action shapes, use `TradeActionWrapper` as shown there.

Training metrics, periodic validation, gamma/lambda/rollout sweeps, and analysis commands are
documented in [docs/experiments.md](docs/experiments.md). The AlphaStar-inspired paradigm
(strategy statistic, teachers, selection, league, exploiters) is documented in
[docs/alphacat.md](docs/alphacat.md). Its z-free variant, the teacher league (cloning a weighted
mix of styled, perturbed and benchmark teachers, then PPO with a KL pull against those
teachers, FAST and the policy itself), is documented in
[docs/teacher_league.md](docs/teacher_league.md).

## Setup

Benchmark opponents (Catanatron and JSettlers bots, as native ports and wrapped originals) are
documented in [the benchmark guide](docs/benchmarks/README.md); [how the agents play](docs/agents.md)
summarises every bot's decision loop.

Python 3.11+. With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
pip install uv
uv sync --extra cpu --extra dev --extra gui     # or --extra cu130 for the RTX 50xx workstation
source .venv/bin/activate           # Linux/macOS (or prefix commands with `uv run`)
.venv\Scripts\Activate.ps1          # Windows PowerShell
pre-commit install                  # ruff + black on every commit
```

The committed `uv.lock` pins shared versions. Plain pip + venv or pip + conda also works: install torch from pytorch.org, then run `pip install -e ".[dev,gui]"`.

## Commands

```bash
pytest -n auto                       # all tests; -m "not slow" skips the 200-game sweep
ruff check . && black --check .
carla simulate --games 5 --agents heuristic random random random --save runs/games
carla simulate --games 5 --agents heuristic random random random --config configs/experiments/domestic_trade.yaml --save runs/trades
carla replay runs/games/game_0000.json.gz --step 120   # position after line #120 of game_0000.txt
carla tournament --config configs/bots.yaml            # win rates with 95% CIs
carla config configs/experiments/gnn.yaml model.belief=gru   # print a resolved config
carla train configs/smoke.yaml       # short end-to-end PPO run
carla train configs/experiments/ppo_mlp_baseline.yaml
carla train configs/experiments/ppo_mlp_trade_decoder.yaml  # multi-card offers; see docs/trade_decoder.md
carla train configs/experiments/ppo_mlp_baseline.yaml --resume runs/<run>/latest.pt ppo.total_env_steps=200000
carla evaluate runs/<run>/latest.pt --opponent heuristic --boards 50 --seed 10000
carla policy-tournament runs/<run-a>/latest.pt runs/<run-b>/latest.pt heuristic random --boards 50 --seed 20000 --csv outputs/policy-tournament.csv
carla gui --play                   # needs the gui extra; play against 3 bots with trading on
carla gui --play --no-trading                     # bank and port trades only
carla gui --watch --opponents heuristic,random    # a live bot game with play/pause/step/seek
carla gui runs/games/game_0000.json.gz            # replay a record
carla strategy-bc configs/experiments/alphacat.yaml --output runs/alphacat/bc --games 2000 --epochs 16 --workers 11
carla league configs/experiments/alphacat_league.yaml   # AlphaCat league; --resume <run dir>
carla league-report runs/alphacat/league/<run>
carla robustness ppo-sampled:<checkpoint>@select --boards 25 --workers 11
carla profile heuristic_city heuristic_expansion heuristic_devcard heuristic --games 50
python scripts/alphacat_pipeline.py                     # BC, league and final evaluation, resumable
carla strategy-bc configs/experiments/teacher_league.yaml --output runs/teacher_league/bc --games 2000 --epochs 16 --workers 11
carla train configs/experiments/teacher_league.yaml --init-from runs/teacher_league/bc/bc.pt   # teacher league
python scripts/benchmark_engine.py
sbatch --array=0-2 scripts/slurm/train.sbatch configs/experiments/ppo_mlp_baseline.yaml
```

## Layout

```
configs/          base.yaml, experiments/ (one ablation = one field), smoke.yaml, bots.yaml
docs/img/         figures (board, UML, heuristic bot: heuristic_setup.png, heuristic_turn.png)
scripts/          benchmark_engine.py, render_board.py, run_experiments.py, analyze_runs.py,
                  train_with_restarts.py, heuristic_figures.py, slurm/train.sbatch
src/carla/
  engine/         rules engine, stdlib only                    [engine]
  config/         experiment config schema + loader            [shared]
  envs/           action heads/masks, observations, envs       [RL]
  rl/             PPO, rollouts, opponent pool, training       [RL]
  models/         torch networks                               [models]
  agents/         Agent interface, bots, registry              [eval/bots]
  eval/           game runner, tournaments, statistics         [eval/bots]
  gui/            Arcade viewer and human play                 [GUI]
  utils/          seeding, run directories
  cli.py          the `carla` command
tests/            mirrors src/carla
```

## Architecture

An arrow means "imports". Nothing imports upwards: `engine` imports no other `carla` package, and torch appears only in `models` and `rl`. This lets each workstream build and test on its own.

```mermaid
flowchart BT
    engine["engine<br/>rules · state · logs"]
    config --> engine
    agents --> engine
    envs["envs<br/>heads · masks · observations"] --> engine
    envs --> agents
    envs --> config
    models["models (torch)"] --> envs
    rl["rl (torch)"] --> models
    eval --> agents
    gui --> agents
```

Class diagram of the main classes (source: `docs/img/uml.dot`, re-render with `dot -Tsvg docs/img/uml.dot -o docs/img/uml.svg`):

![UML class diagram](docs/img/uml.svg)

Three contracts connect the workstreams:

1. **Observations**: `envs/observation.py` lists the arrays. Seats are relative (0 = the actor), and there are no board coordinates.
2. **Action masks**: `envs/action_space.py` documents the heads and the mask table.
3. **Policy output**: `models/base.py` defines `PolicyOutput`; the factored distribution scores the baseline heads, and the optional trade distribution adds exact offer log-probabilities and sampled token entropy.

Current training batches MLP or GNN actions across Gymnasium environments in each CPU rollout process and performs synchronous on-policy PPO updates. With a league opponent pool, the opponent seats played by networks are batched per network in the same processes. See [docs/ppo_mlp_baseline.md](docs/ppo_mlp_baseline.md), [docs/ppo_gnn_baseline.md](docs/ppo_gnn_baseline.md), and the full-model section of [docs/experiments.md](docs/experiments.md#full-model-training). The planned semi-asynchronous design is:

```mermaid
flowchart LR
    subgraph cpu["CPU · runtime.num_workers processes"]
        W["RolloutWorker<br/>envs_per_worker × CatanAECEnv<br/>policy copy + opponent pool"]
    end
    W -- "RolloutBatch + policy version" --> L["Learner (GPU)<br/>PPOLearner.update"]
    L -- "new weights" --> W
```

## Engine

```python
from carla.engine import Game, GameRecord

game = Game(seed=42)                       # board and dice both follow from the seed
while not game.is_over:
    game.step(game.legal_actions()[0])     # legal_actions() is what the masks encode
snap = game.snapshot()                     # cheap full copy; game.restore(snap) for search
record = GameRecord.from_game(game)        # every decision + its chance outcome
record.save("game.json.gz"); record.save_text("game.txt")
position = GameRecord.load("game.json.gz").replay(120)   # load into any position
```

![Board ids](docs/img/board.png)

```mermaid
stateDiagram-v2
    [*] --> SETUP_SETTLEMENT
    SETUP_SETTLEMENT --> SETUP_ROAD
    SETUP_ROAD --> SETUP_SETTLEMENT: snake order 0-1-2-3-3-2-1-0
    SETUP_ROAD --> PRE_ROLL: seat 0 starts
    PRE_ROLL --> MAIN: roll ≠ 7
    PRE_ROLL --> DISCARD: 7, someone holds > 7 cards
    PRE_ROLL --> MOVE_ROBBER: 7 / knight
    DISCARD --> MOVE_ROBBER
    MOVE_ROBBER --> MAIN: after the roll
    MOVE_ROBBER --> PRE_ROLL: knight before the roll
    MAIN --> MOVE_ROBBER: knight
    MAIN --> ROAD_BUILDING: Road Building card
    ROAD_BUILDING --> MAIN
    MAIN --> TRADE_RESPONSE: trade offer or invitation
    TRADE_RESPONSE --> TRADE_CONFIRM: the three others answered
    TRADE_CONFIRM --> MAIN: trade or cancel
    MAIN --> PRE_ROLL: end turn
    MAIN --> GAME_OVER: 10 VP or turn limit
```

- **Actions** are `Action` named tuples whose fields are the policy heads (type, corner, edge, tile, player, dev, resource, resource2, trade). Every enumerable action is a pre-built singleton with an index in `ACTION_INDEX`.
- **Hidden information.** The engine treats other seats' hands and development cards as hidden. `Event.visible_to(seat)` redacts the event stream, and a test checks that the observation encoder leaks neither.
- **Determinism.** Board and dice use separate RNG streams derived from the seed. Logs store each chance outcome (dice, card drawn, card stolen) and a per-step state hash, so a replay is exact and any divergence is reported.
- **Rule choices.** Discards are made one card at a time, in turn order from the roller. The robber's victim is chosen with the move. Number tokens are laid as in the official variable set-up (letter order along a spiral from a random coastal corner, skipping the desert), so 6s and 8s, equal numbers, and 2 and 12 never touch. Victory is checked for the player whose turn it is, so points gained on someone else's turn win at the start of your own. `engine.max_turns` truncates stalled games.
- **Speed** (one core of a cloud container): ~50 random games/s (~64k decisions/s), ~95 heuristic games/s, ~3.8k learner steps/s through `CatanEnv`. Throughput scales with processes. Cython is not needed so far; profile `rules.legal_actions` and `ObservationEncoder.encode` first.

## Conventions

- **Reproducibility.** Every run is one config file plus dotted overrides. `carla train` saves the resolved config and the git commit in its run directory. Derive every seed with `derive_seed(config.seed, ...)`.
- **Seats.** The engine uses absolute seats 0-3. Envs and models use seats relative to the actor.
- **Tests.** Every rule change comes with a test. `tests/engine/scenario.py` builds hand-made positions and checks every invariant.
- **Docs.** This README covers the overall architecture; focused protocols live in `docs/`.

## Design decisions

- **Own engine.** We need full control over state, snapshot/restore for search, and exact replays.
- **Hand-rolled message passing instead of PyG/DGL.** The board graph is the same in every game, so a batch shares fixed index tensors (`models/graph.py`). This avoids extension wheels on the cluster and on CUDA 13.
- **uv instead of poetry or plain venv.** It is fast, has a lockfile, and selects CPU vs CUDA torch through extras. Standard `pyproject.toml` keeps pip working.
- **Own self-play env instead of PettingZoo.** `CatanAECEnv` follows the agent-environment-cycle pattern, and `CatanEnv` is the Gymnasium single-learner wrapper. The conditional masks do not fit PettingZoo's flat `action_mask`, and workers must choose the policy for each seat. An adapter can be added later.

## Contribute
2026 - Original CARLA engine, RL, GUI and test code is intellectual property of Rafael Reis, Lucas Bessai, Suraj Vadulas and Dan Suissa. Reused benchmark adapter code and derived ports retain their upstream attribution and licenses; see the notices in the adapter directories.
Starting Jan 2027, contributions are welcome - If you want to contribute to the project, fork the repository and submit a PR.

## References

Our learning was shaped and influenced by the brilliant contributions to the fields of deep reinforcement learning and Catan AI:

**Catan AI**

- [Settlers RL](https://settlers-rl.github.io/) - Henry Charlesworth. Deep RL for the full four-player game with player trading; the closest prior work to CARLA.
- [Catanatron](https://github.com/bcollazo/catanatron) - Bryan Collazo. Fast open-source Catan simulator with value-function and alpha-beta bots.
- [JSettlers2](https://github.com/jdmonin/JSettlers2) - Robert S. Thomas, Jeremy D. Monin et al. The classic Java Settlers client and its long-standing heuristic robot.
- [Playing Catan with Cross-Dimensional Neural Network](https://doi.org/10.1007/978-3-030-63833-7_49) - Gendre and Kaneko (ICONIP 2020).
- [Monte-Carlo Tree Search in Settlers of Catan](https://doi.org/10.1007/978-3-642-12993-3_3) - Szita, Chaslot and Spronck (ACG 2009).

**Deep reinforcement learning**

- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) - Schulman et al. (2017).
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) - Schulman et al. (2016).
- [Mastering the Game of Go with Deep Neural Networks and Tree Search](https://doi.org/10.1038/nature16961) - Silver et al. (Nature 2016).
- [Dota 2 with Large Scale Deep Reinforcement Learning](https://arxiv.org/abs/1912.06680) - Berner et al. (OpenAI Five, 2019).
- Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping - Ng, Harada and Russell (ICML 1999).
- [Deep Reinforcement Learning That Matters](https://doi.org/10.1609/aaai.v32i1.11694) - Henderson et al. (AAAI 2018).
- [Graph Representation Learning](https://www.cs.mcgill.ca/~wlh/grl_book/) - William L. Hamilton (2020).
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Vaswani et al. (NeurIPS 2017).
