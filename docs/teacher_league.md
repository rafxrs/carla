# Teacher league: anti-forgetting without a strategy statistic

The teacher league is a simpler alternative to AlphaCat's strategy statistic z
([alphacat.md](alphacat.md)). It keeps what made AlphaStar robust and drops the parts that did
not carry over to Catan.

## Why

AlphaStar did not use z to choose a plan at play time. Its Battle.net agents ran *the
unconditional policy* (Vinyals et al. 2019, "Empirical evaluation"). z, the pseudo-rewards and
the KL to the supervised policy were there for **exploration and diversity**: they kept RL
practising many human strategies instead of collapsing onto one. Robustness against varied
opponents came from the **league**, which kept sending the main agent back to every frozen
player and exploiter it still lost to.

AlphaCat's z did not keep that role in Catan:

- **z repeats the board.** z records the first 10 purchases (4 kinds) and 7 counts, but not
  *where* anything was built, while much of a Catan strategy is placement. The teachers' style
  is largely visible from the board, so the clone barely read z (mean pairwise KL 0.014 on held
  states).
- **The selector collapsed.** It got a handful of decisions per game, trained only by the win/loss
  advantage, and became uniform after league training. AlphaStar has no selector.
- **CARLA has no dense human data.** Three deterministic teachers give three points, not the
  spread of strategies that made human z's informative.

## Design

1. **Teachers: many bots, including perturbed copies.** `carla strategy-bc` clones a weighted mix
   of registry agents (`imitation.teachers`): the baseline heuristic, every styled bot
   (`heuristic_city`, `_expansion`, `_devcard`, `_contest`), perturbed copies of them
   (`heuristic_city~0.2`), and the JSettlers FAST port (`jsettlers-fast-native`). Teacher games
   are allocated in proportion to the weights, and tables are drawn from `imitation.tables`.
2. **The model: the strategy network without z.** It keeps the LSTM core (`model.encoder:
   strategy`, `core: lstm`) with `strategy_conditioning` and `strategy_selector` off and
   `strategy.enabled: false`. The policy has to plan in its recurrent state.
3. **RL: a KL pull toward the clone over every head.** The pull is annealed
   (`reference_kl_coef` 0.1 to `reference_kl_final` 0.02 over 5M decisions,
   `reference_kl_heads: all`). It keeps the teachers' behaviours, saving up for purchases
   included (`full_trade_production_bc_kl`), while RL improves on them.
4. **Opponents: the same teachers, FAST, the policy itself and its snapshots** (`opponents.pool`,
   resampled every episode). FAST takes 30% of the seats, as in `full_trade_league_fast`, so
   beating bots that accept lopsided trades or never contest largest army stops being enough.

Evaluation plays without any strategy input: there is none.

### Perturbed teachers

`<bot>~<scale>` builds a styled bot that draws new style parameters at every `reset`, seeded by
the game seed (`carla.agents.strategic.perturb_style`):

- resource weights and goal values are multiplied by exp(N(0, scale)) each;
- knight eagerness, rival racing (`contest`) and trade caution are shifted by N(0, scale) and
  kept in [0, 1];
- whether the style races for longest road is kept, so the plan keeps its character.

One name covers a family of nearby players. Only bots with style parameters can be perturbed:
the `StrategicHeuristic` styles. The baseline heuristic, the frozen `_v1` bots and benchmark
ports cannot.

## Extending it

| To | Change |
| --- | --- |
| add a heuristic style | add a `Style` to `STYLES` in `carla/agents/strategic.py`; `heuristic_<name>` and its perturbed copies are registered automatically |
| add a bot of another kind | register it in `carla/agents/registry.py` (`AGENTS`); set `perturbable = True` on the class if it reads `self.style` |
| change who teaches | edit `imitation.teachers` (name, weight); `imitation.tables` sets the demonstration tables |
| change who trains against it | edit `opponents.pool` (`kind: agent, name: <registry name>`, or `self`, `snapshot`, `checkpoint`) |
| change the pull | `ppo.reference_kl_coef`, `reference_kl_final`, `reference_kl_anneal_steps`, `reference_kl_heads` |
| validate against other tables | `eval.opponents`: registry names or comma-separated tables of three |

Any registry name works in all of these, including perturbed bots, benchmark ports and
`ppo:<checkpoint>`. Agents that run in another process (`jsettlers-*-adapted`, `external`) are
refused as teachers and training opponents.

### Benchmark bots

| Bots | Needs | Teacher / training opponent | Validation and `carla evaluate` |
| --- | --- | --- | --- |
| `jsettlers-fast-native`, `jsettlers-smart-native`, `native-f`, `native-ab2`, `native-*-upstream` (ports) | nothing | yes | yes |
| `catanatron-f`, `catanatron-ab2` (original Catanatron code) | `uv sync ... --extra benchmarks` | yes | yes |
| `jsettlers-fast-adapted`, `jsettlers-smart-adapted` (original Java robot) | a JDK and `python scripts/setup_benchmarks.py` ([benchmarks](benchmarks/README.md)) | no: they run in another process | yes |

Original Catanatron decisions depend on Python's string hashing. Any `carla` command whose
arguments or config name a `catanatron-*` bot re-runs itself with `PYTHONHASHSEED=0` when no
fixed seed is set, so cloning, training and evaluation with them stay reproducible.

## Running it

```bash
# Quick end-to-end check (seconds)
carla strategy-bc configs/teacher_league_smoke.yaml --output runs/teacher_league_smoke/bc --games 8 --epochs 1 --eval-boards 1
carla train configs/teacher_league_smoke.yaml --init-from runs/teacher_league_smoke/bc/bc.pt

# Full run
carla strategy-bc configs/experiments/teacher_league.yaml --output runs/teacher_league/bc --games 2000 --epochs 16 --workers 11
carla train configs/experiments/teacher_league.yaml --init-from runs/teacher_league/bc/bc.pt

# Look at a teacher mix before cloning it
carla profile heuristic_city~0.2 heuristic_expansion~0.2 heuristic_devcard~0.2 heuristic_contest~0.2 --games 10 --config configs/experiments/teacher_league.yaml
```

## Experiments

All runs use equal decision budgets, held-out boards and sampled play.

| Run | Question |
| --- | --- |
| A. `full_trade_league_heuristic` (baseline heuristic clone, action-type KL) | baseline |
| B. `teacher_league` | does teacher variety plus an all-heads KL help? |
| C. B plus a teacher-identity input (style and perturbation parameters, dropped in BC), unconditional evaluation | does conditioning add anything? |
| D. C plus on-policy teacher cross-entropy in conditioned episodes | does querying teachers on the learner's states help? |

Report the unconditional win rate against the heuristic table, three FAST bots, the mixed
teacher table and SMART, plus the worst table (`carla robustness`). For forgetting, report win
rates against early snapshots and each teacher over the run; for variety, build statistics
across boards (`carla profile`). C and D are not implemented yet. If B gets most of the gain,
the teacher league needs no z at all.
