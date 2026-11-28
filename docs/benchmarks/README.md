# Benchmark bots

CARLA ships reference opponents from two published Catan AIs: Catanatron (commit `ecf9311`)
and JSettlers2 (2.6.10). Each comes as a **port**, native Python running on CARLA's engine,
and a **wrapper**, the original code driven through an adapter. Benchmark trained models
against the ports. The wrappers exist to validate the ports. How each bot plays is described
in [agents.md](../agents.md). Changing the bots: [maintenance.md](maintenance.md); how the
ports were built: [archive/](archive/).

## Setup

```powershell
python scripts/setup_benchmarks.py          # pinned Catanatron + JSettlers JAR (SHA-checked) + Java adapter
$env:JSETTLERS_JAR = (Resolve-Path outputs/benchmark-deps/jsettlers-2.6.10-full.jar).Path
$env:CARLA_JSETTLERS_CLASSES = (Resolve-Path outputs/benchmark-deps/jsettlers-classes).Path
$env:PYTHONHASHSEED = "0"                   # Catanatron is only reproducible with fixed string hashing
```

Ports need neither Java nor Catanatron. Wrappers need Git, uv and a JDK. Rebuild the adapter
after editing `adapters/jsettlers/` with `python scripts/setup_benchmarks.py --skip-catanatron`.

## Benchmarking a trained model

**Start here if you have a checkpoint and want its benchmark numbers.** Steps 1 and 2 run on
the ports, so they need neither Java nor Catanatron.

### 1. Run the suite

```powershell
uv sync --extra cpu --extra dev                     # or --extra cu130; torch is needed
python scripts/benchmark_policy.py runs/<run>/latest.pt --boards 160 --seed 20000
```

[`scripts/benchmark_policy.py`](../../scripts/benchmark_policy.py) plays the policy in one
seat against three copies of each opponent. Every board is played with the policy in all four
seats, under the rules the checkpoint was trained with (domestic trading on or off). It runs
in parallel and journals every game, so rerunning the same command resumes an interrupted run.
Results go to `runs/<run>/benchmark-seed20000/`: `summary.md` (the table to report),
`summary.json`, `games.jsonl` (one row per game) and `manifest.json` (checkpoint hash and
source archive). At 160 boards expect roughly 1 hour on 16 cores for a checkpoint without
trading, and roughly 2 hours with trading, which adds two opponents (estimated from the
per-game times of these bots; SMART and AB2 dominate). Use `--boards 40` while
iterating.

| Opponent | Why it is in the suite | Heuristic, trading off | Heuristic, trading on |
| --- | --- | ---: | ---: |
| `heuristic` | Sanity reference: a trained policy should beat CARLA's own rule bot. | 0.25 (by symmetry) | 0.25 (by symmetry) |
| `jsettlers-fast-native` | **Main benchmark.** JSettlers' FAST robot, the open-source community's standard opponent. The port matches the original decision by decision and in strength. | 0.252 | 0.259 |
| `jsettlers-smart-native` | **Main benchmark.** JSettlers' stronger SMART robot (win-time projection). | 0.206 | 0.300 |
| `native-f-upstream` | A second, independent family of bots (Catanatron's value function), so a win is not tied to one bot's habits. Catanatron never trades. | 0.330 | |
| `native-ab2-upstream` | Catanatron's depth-2 alpha-beta search, its strongest published bot. | 0.290 | |
| `jsettlers-fast-guarded` | Trading checkpoints only. FAST with a trade guard, harder to farm for trades (see [below](#the-guarded-variant)). | | 0.266 |
| `jsettlers-smart-guarded` | Trading checkpoints only. SMART with the trade guard. | | 0.261 |

The heuristic columns come from 640 games each (160 boards in all four seats). The trading-on
JSettlers figures are those with counteroffers judged, as the registry ports do. 0.25 is parity
in a four-player game. Catanatron with trading on was not measured. Its bots never trade, so a
trading checkpoint plays it under trading rules with three partners that always decline.

### 2. For a trading checkpoint, check where the edge comes from

JSettlers' trading is easy to exploit (see [Trading against JSettlers](#trading-against-jsettlers)):
the CARLA heuristic gains about 14 points against SMART from its own trades alone. A trained
policy can learn the same trick, so before calling it stronger:

- **Compare plain and guarded.** `summary.md` reports the trade-farming gap: the win rate
  against the plain port minus the rate against the guarded one, paired by board and seat. A
  large positive gap means the policy farms trades. A real improvement holds against both.
- **Train the same model with trading off** (`engine.allow_domestic_trade=false`, everything
  else unchanged) and benchmark it with the same `--seed` and `--boards`. The difference
  between the two checkpoints against `jsettlers-*-native` is what trading is worth to this
  model.
- **Look at the trades themselves:**

  ```powershell
  python scripts/jsettlers_trade_diagnostics.py --agent ppo:runs/<run>/latest.pt `
      --strategy smart --boards 20 --variants consider guarded
  ```

  This gives per-game proposals, acceptances, counteroffers and completed trades. Compare them
  with the heuristic's rows in [Why it is exploitable](#why-it-is-exploitable).
  (`--agent-trades off` only works for rule-based agents; a policy decodes from the game's own
  masks, so the script refuses. Use the trading-off checkpoint instead.)

### 3. Optional: check against the original programs

These are slower and external to CARLA's referee. They confirm that a result is not an
artefact of the ports or of CARLA's rules.

```powershell
python scripts/run_jsettlers_benchmark.py --agent ppo:runs/<run>/latest.pt --games 10       # real JSettlers server, trading off
python scripts/run_catanatron_benchmark.py --agent ppo:runs/<run>/latest.pt --opponents ab2 --boards 25
```

The first needs the Java setup above, and the second needs Catanatron.

### 4. Report

Give, for each opponent: win rate with its 95% interval and the number of games; the rules
(CARLA referee, trading on or off); the test seed and board count; and the checkpoint
(`manifest.json` has its hash). For trading checkpoints, also give the trade-farming gaps, and
label guarded results as CARLA variants, not JSettlers. When comparing two models, use the same
`--seed` and `--boards` so their games are paired.

### Rules that keep the numbers honest

| Rule | Why |
| --- | --- |
| Use test boards (`--seed 20000`), never the validation seed used during training (`eval.seed`, 10000 by default). | Checkpoints are selected on validation boards, so scores there are optimistic. The script refuses the validation seed. |
| Use at least 160 boards (640 games) for reported numbers. | Four-player results are noisy. While these benchmarks were built, runs of 32 to 100 games were off by up to 18 points from the 640-game result. |
| Play every board in all four seats; the script does this. | Seat order matters in Catan. Rotating seats removes it and pairs games across models. |
| Play greedily (the default). | Sampled play adds noise, and its results depend on how the work is split. |
| With trading, use the registry ports (`jsettlers-*-native`, `-guarded`). Never use the Java wrappers' default or `compatibility="java-adapter"` without `counteroffers="consider"`. | Those confirm counteroffers unexamined, which inflated the heuristic from about 0.26 to 0.30 up to 0.40. |
| Benchmark against the ports, not the wrappers. | The wrappers are slow, run out of process, and exist only to validate the ports. |
| Fix `PYTHONHASHSEED`; the scripts do it themselves. | Catanatron code iterates sets of strings, so it is only reproducible with fixed string hashing. |

## Agents

| Registry name | What it is | Use |
| --- | --- | --- |
| `native-f-upstream`, `native-ab2-upstream` | Catanatron ValueFunction / AlphaBeta(2) ports, upstream chance handling | **benchmark** |
| `native-f`, `native-ab2` | the same ports with exact expectations (a better-defined variant, not upstream) | label as CARLA variants |
| `jsettlers-fast-native`, `jsettlers-smart-native` | JSettlers FAST / SMART ports, with domestic trading | **benchmark** |
| `jsettlers-fast-guarded`, `jsettlers-smart-guarded` | the same ports with a trade guard (`trade_guard="relative"`), harder to farm for trades | **benchmark with trading**; label as CARLA variants |
| `catanatron-f`, `catanatron-ab2` | original Catanatron code on a reconstructed world | validation |
| `jsettlers-fast-adapted`, `jsettlers-smart-adapted` | original Java robot in a sidecar process | validation |
| `heuristic`, `random`, `ppo:<checkpoint>` | CARLA's own bots and trained policies | |

All bots see only their own cards and public counts. Catanatron search plans in a sampled
world consistent with public inventories. JSettlers bots track known and unknown resources
from events, as the Java robot does.

## Running benchmarks

```powershell
carla tournament --config configs/benchmarks/jsettlers_smart_native.yaml --games 20 --seeds 55201
carla policy-tournament runs/x/latest.pt native-ab2-upstream jsettlers-smart-native heuristic --boards 50
carla evaluate runs/x/latest.pt --opponent jsettlers-smart-native --boards 50
python scripts/run_benchmarks.py --opponents native-f-upstream jsettlers-fast-native --boards 10
```

`run_benchmarks.py` seats one agent against three copies of each bot, every board in all four
seats, and writes a manifest, a per-game journal, replays and a summary. Failed games are
recorded and never replaced.

**On the originals' own engines** (external checks, not the main benchmark):

```powershell
python scripts/run_catanatron_benchmark.py --agent ppo:runs/x/latest.pt --opponents ab2 --boards 25
python scripts/run_jsettlers_benchmark.py --agent ppo:runs/x/latest.pt --games 10
```

The first seats any CARLA agent in Catanatron's engine through a CARLA mirror that replays
every move and is checked against Catanatron's state at each decision. The second runs the
real JSettlers server against original SMART robots. It supports heuristic, random, native
JSettlers and PPO seats, with domestic trading off.

## PPO training and evaluation

- **Training opponents:** `kind: agent` with a registry `name`, or `kind: checkpoint` with a
  `path` (see `configs/experiments/ppo_vs_ports.yaml`). They must run in process, because
  rollout workers are pickled, so the Java wrappers are refused.
- **Validation and evaluation:** `eval.opponents` and `carla evaluate --opponent` accept any
  registry name. For the full reported benchmark, use `scripts/benchmark_policy.py` (see
  [Benchmarking a trained model](#benchmarking-a-trained-model)).
- **Foreign referees:** checkpoints accept `max_turns`, `board_seed` and `catanatron_rules` as
  recorded overrides. Checkpoints trained with domestic trading need
  `--allow-trading-override` on Catanatron's engine.

## Fidelity of the ports

Native against original, comparing every decision of the target seat with the original's
move applied ([results/policy_corpus.json](results/policy_corpus.json)):

| Port | Where compared | Decisions agreeing |
| --- | --- | --- |
| `native-f-upstream` | Catanatron's engine, 16 games | 1381/1381 (100%); whole games reproduce exactly when seated |
| `native-ab2-upstream` | Catanatron's engine, 16 games | 984/986 (99.8%); whole games reproduce exactly when seated |
| `jsettlers-fast-native`, `-smart-native` | CARLA, Java wrapper as reference, 128 games, trading on and off | 13,869/13,871 (one position) |
| the same, both judging counteroffers (`counteroffers="consider"`) | CARLA, 32 games, trading on, 340 trade confirmations | 4,670/4,672 (one position, not a trade decision) |

```powershell
python scripts/check_catanatron_policy.py compare --bots f ab2 --seeds 12 31 47 58 --information open --chance upstream
python scripts/check_jsettlers_policy.py --compatibility java-adapter --seed 31 --seats 0 1 2 3 --max-decisions 400 --trading
python scripts/check_jsettlers_policy.py --compatibility java-adapter --counteroffers consider --seed 31 --seats 0 1 2 3 --max-decisions 400 --trading
python scripts/run_strength_parity.py --boards 160 --output outputs/benchmarks/parity
```

`run_strength_parity.py` checks playing strength rather than single decisions. It seats the
CARLA heuristic against three copies of each port and of each wrapper on shared seeds, and
reports the paired difference in the heuristic's win rate, with a board-clustered interval
and an equivalence verdict (±5 points by default). The same run places the heuristic
relative to every bot. `--retry-failures` replays failed games after a fix.

Results ([results/strength_parity.json](results/strength_parity.json); seed 7000552, 320
boards for Catanatron and 160 for JSettlers, each in all four seats; 0.25 is parity):

| Pair | Trading | Heuristic vs original | Heuristic vs port | Original minus port (95% CI) | Verdict |
| --- | --- | --- | --- | --- | --- |
| Catanatron F | off | 0.316 | 0.330 | −0.014 [−0.037, +0.009] | equivalent |
| Catanatron AB2 | off | 0.291 | 0.290 | +0.002 [−0.018, +0.020] | equivalent |
| JSettlers FAST | off | 0.245 | 0.252 | −0.006 [−0.013, −0.002] | equivalent |
| JSettlers FAST | on | 0.400 | 0.402 | −0.002 [−0.011, +0.008] | equivalent |
| JSettlers SMART | off | 0.205 | 0.206 | −0.002 [−0.013, +0.009] | equivalent |
| JSettlers SMART | on | 0.400 | 0.406 | −0.006 [−0.022, +0.011] | equivalent |

The CARLA heuristic is about even with FAST and below SMART without trading, and beats both
Catanatron bots. The trading-on rows (about 40% against either JSettlers bot) are correct as a
port-versus-wrapper check but overstate the heuristic: both bots there confirm counteroffers
without judging them. The next section explains this and gives the numbers to use instead.

## Trading against JSettlers

JSettlers is a strong benchmark for building and planning, but its trading is easy to farm.
A bot that proposes a one-for-one trade on most turns and counters most offers, as the CARLA
heuristic does, wins far more often once domestic trading is on. Treat trading-on results
against the plain ports with care, and report them next to the guarded variants below.

### Why it is exploitable

1. **Counteroffers were confirmed unexamined.** In real JSettlers, a counteroffer reaches the
   robot as a new offer and goes through `considerOffer2`. The CARLA adapter
   (`CarlaAgent.java`, phase `TRADE_CONFIRM`) instead confirmed the first legal partner, and
   the port reproduced this in `java-adapter` mode. The heuristic answers most JSettlers
   proposals with its own "my surplus card for the card I need" counteroffer, so the robots
   gave away cards they never evaluated. This is an adapter artefact, not JSettlers behaviour.
   `counteroffers="consider"` fixes it in both the wrapper and the port.
2. **Acceptance is purely self-interested.** `considerOffer2` accepts any offer that shortens
   the robot's own build time toward its next planned piece. It checks the proposer only when
   the proposer is close to winning (win ETA of 25 rolls or less) or racing it for the same
   spot. A one-card trade that saves the robot a roll and completes the proposer's settlement
   is accepted. Few proposals pass (2 to 3 of about 18 per game below), but proposing costs
   nothing, so a bot that proposes every turn to three robots collects every trade that does.
3. **The robots model their partners as JSettlers robots.** `makeOffer` only proposes what it
   predicts the recipient's `considerOffer2` would accept, and `considerOffer2` predicts the
   sender's target with the robot's own planner. Against a different bot both predictions are
   often wrong: its proposals get countered, and it misjudges what a trade is worth to the
   other side. In three logged SMART games, the predicted target showed no gain for the
   heuristic in 175 of 218 offers it judged.

Per-game trade counts for the heuristic against three ports
([results/trade_diagnostics.json](results/trade_diagnostics.json); 20 boards × 4 seats,
trading on):

| Bot | Confirm rule | Heuristic proposals | Bot acceptances | Heuristic counteroffers | Counteroffers confirmed | Trades with the heuristic |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FAST | first (old adapter) | 16.1 | 1.5 | 12.4 | 4.7 | 8.1 |
| FAST | consider | 16.5 | 1.6 | 14.9 | 0.4 | 3.8 |
| FAST | consider + guard | 16.9 | 1.1 | 15.0 | 0.3 | 4.0 |
| SMART | first (old adapter) | 18.0 | 2.1 | 17.6 | 5.0 | 8.6 |
| SMART | consider | 18.6 | 2.8 | 20.6 | 0.5 | 5.2 |
| SMART | consider + guard | 18.7 | 1.9 | 22.5 | 0.3 | 4.6 |

With the old adapter, more than half of the heuristic's trades were counteroffers the robots
never judged.

### Strength once counteroffers are judged

Same design, seeds and boards as above (160 boards in all four seats, trading on), with both
bots set to `counteroffers="consider"`
([results/strength_parity_counteroffers.json](results/strength_parity_counteroffers.json)):

| Bot | Heuristic win rate (95% CI) | Paired difference (95% CI) | Without trading (above) |
| --- | --- | --- | --- |
| FAST wrapper | 0.258 [0.223, 0.295] | wrapper − port: −0.002 [−0.011, +0.008], equivalent | 0.245 |
| FAST port | 0.259 [0.225, 0.297] | | 0.252 |
| `jsettlers-fast-guarded` | 0.266 [0.230, 0.303] | port − guarded: −0.006 [−0.034, +0.020] | |
| SMART wrapper | 0.292 [0.255, 0.330] | wrapper − port: −0.008 [−0.025, +0.008], equivalent | 0.205 |
| SMART port | 0.300 [0.261, 0.341] | | 0.206 |
| `jsettlers-smart-guarded` | 0.261 [0.230, 0.295] | port − guarded: +0.039 [−0.002, +0.081] | |

Judging counteroffers removes the whole trading edge against FAST (0.40 to 0.26, against
0.245 without trading) and most of it against SMART (0.40 to 0.30, against 0.205). The port
stays equivalent to the wrapper in this mode.

The edge left against SMART comes from the heuristic's own trades, not from the robots'
trades among themselves. On 40 boards, each in all four seats, a heuristic that never trades
with players (bank and port trades only) wins 0.113 against three trading SMART ports, and
0.256 when it trades: its own trades are worth about 14 points
(`jsettlers_trade_diagnostics.py --agent-trades off`, below; a check on the first 40 parity
boards gave 0.169 against 0.344). Both no-trade figures are below the 0.205 with trading off
altogether, so the robots' trades among themselves help them; they do not explain the
heuristic's edge.

### The guarded variant

`jsettlers-{fast,smart}-guarded` (`trade_guard="relative"` on the port, with counteroffers
judged) adds one rule to the robot's own answers: accept only if the trade saves it at least
as many estimated rolls toward its target as it saves the proposer toward **any** piece (road,
settlement, city or development card). Otherwise it counters, as the original does for offers
that do not help it. Its predictions of what other robots would accept stay the original
ones, so its own proposals are unchanged.

Measuring the proposer's gain toward any piece, not toward the target the robot predicts for
it, is deliberate. A first version used the predicted target. Against the heuristic, that
prediction showed no gain for about four offers in five, so the guard almost never fired and
the heuristic's win rate did not move (paired difference −0.013 [−0.039, +0.013] for FAST and
+0.008 [−0.033, +0.047] for SMART; its games are kept as
`games_superseded_guard_predicted_target.jsonl` in the parity output).

What the guard does:

- **Against SMART it removes some of the remaining edge.** It accepts the heuristic's
  proposals less often (2.8 to 1.9 per game) and lowers its win rate from 0.300 to 0.261. The
  paired difference is +0.039 [−0.002, +0.081], so it is suggestive at 640 games, not
  conclusive. On the 40-board decomposition, the heuristic's own trades are worth about 8
  points against the guarded robots (0.231 against 0.156 without trading), down from 14.
- **Against FAST it changes nothing measurable** (−0.006 [−0.034, +0.020]). Once
  counteroffers are judged there is no trading edge left to remove.
- **It is not a JSettlers fix.** The guarded robots are a CARLA variant, never to be compared
  with the Java robot as if they were the original. Against SMART the heuristic still gains
  about 5 points from trading over the no-trading row.

### Which bots to benchmark against

- **No domestic trading:** `jsettlers-{fast,smart}-native`, which are equivalent to the
  original robots.
- **Domestic trading:** report both `jsettlers-{fast,smart}-native` and
  `jsettlers-{fast,smart}-guarded`. The plain registry names already judge counteroffers,
  because their default `compatibility="native"` does; only `java-adapter` mode and the
  wrapper default to `"first"`. (The port rows above ran in `java-adapter` mode, to pair with
  the wrapper; the registry default differs from them only in the declared CARLA
  adaptations.) The plain ports are closest to the original robots; the
  guarded ones are harder to farm. A trained policy that beats the plain ports much more often
  than the guarded ones is probably farming trades, not out-playing the robots.

```powershell
carla evaluate runs/x/latest.pt --opponent jsettlers-smart-native --boards 50
carla evaluate runs/x/latest.pt --opponent jsettlers-smart-guarded --boards 50
python scripts/run_strength_parity.py --pairs jsettlers-fast jsettlers-smart --trading on `
    --counteroffers consider --extra-bots jsettlers-fast-guarded jsettlers-smart-guarded `
    --output outputs/benchmarks/parity-consider
python scripts/jsettlers_trade_diagnostics.py --strategy smart --boards 20
python scripts/jsettlers_trade_diagnostics.py --strategy smart --boards 40 `
    --variants consider guarded --agent-trades off
```

### Further ways to harden JSettlers trading

The guard is deliberately small. Stronger options, each best kept as a separate CARLA variant:

- Weigh trades by the proposer's standing: refuse any trade that completes a build for the
  leader or for a player a few VP from winning, not only below a win ETA of 25 rolls.
- Cap completed trades per partner per turn or per game, so one opponent cannot farm all
  three robots in turn.
- Estimate the proposer's gain from its public production and the cards it asks for, not only
  from the cards the robot has tracked. Unknown cards make the guard's estimate conservative.
- Replace the JSettlers-robot model of partners with an opponent-specific one, so `makeOffer`
  stops proposing trades another bot will only counter.

## Declared differences

Report results with these conditions:

- **Rules.** Under CARLA's referee all bots play official rules. Catanatron's own engine differs
  on bank shortages, discard order, road counting and Longest Road after a cut;
  `EngineConfig.catanatron_rules` reproduces them, and the mirror uses it. JSettlers' bank is
  unlimited; under CARLA a bank trade the bank cannot pay is skipped and the turn ends, in the
  port and the wrapper alike.
- **Randomness.** Under CARLA, the upstream-mode ports draw from their own seeded RNG, so they
  match the originals statistically, not move for move.
- **Trading protocol.** JSettlers accepts immediately. CARLA collects every response and the
  proposer confirms one partner. With `counteroffers="first"` (the wrapper's default, and the
  port's in `compatibility="java-adapter"`) the robot confirms the first legal partner without
  judging a counteroffer, which real JSettlers robots never do; `counteroffers="consider"`
  judges it with `considerOffer2` first, in the wrapper and the port alike. The published
  trading-on parity rows use `"first"`; see [Trading against JSettlers](#trading-against-jsettlers).
  Catanatron never trades.
- **Known gap.** One JSettlers position diverges: two equal-length road paths, ordered by Java's
  setup-time graph expansion.

## Adding a bot

Implement `carla.agents.base.Agent` (`reset`, `act`; optionally `observe`, `finish`, `close`),
or speak the JSON-lines `carla-agent` v1 protocol from any runtime
(`scripts/example_external_agent.py`, `AgentSpec("external", {"command": [...]})`). Errors,
timeouts and illegal moves abort the game. Pin the upstream code, and compare decisions with
a whole-policy diagnostic before calling a port faithful.

## Tests and licensing

```powershell
python -m pytest tests/agents -q            # Java tests skip without the JSettlers environment
```

`.github/workflows/benchmark-adapters.yml` runs the adapter tests on Windows and Linux.
Reused and ported code is GPL-3.0-or-later; notices are in `adapters/jsettlers/` and
`src/carla/agents/catanatron/vendor/`, and each derived module names its upstream source.
