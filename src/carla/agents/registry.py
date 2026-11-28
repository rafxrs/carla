"""Agents by name, so configs and worker processes can build them (`make_agent("heuristic")`)."""

import functools
from collections.abc import Callable

from carla.agents.api import AgentSpec
from carla.agents.base import Agent
from carla.agents.heuristic import HeuristicAgent
from carla.agents.random_agent import RandomAgent
from carla.agents.strategic import STYLES, StrategicHeuristic
from carla.agents.strategic_v1 import CityHeuristicV1, DevCardHeuristicV1, ExpansionHeuristicV1

BENCHMARKS = (
    "catanatron-f",
    "catanatron-ab2",
    "native-f",
    "native-ab2",
    "native-f-upstream",
    "native-ab2-upstream",
    "jsettlers-smart-adapted",
    "jsettlers-fast-adapted",
    "jsettlers-smart-native",
    "jsettlers-fast-native",
)

AGENTS: dict[str, Callable[[], Agent]] = {
    "random": RandomAgent,
    "random_flat": lambda: RandomAgent(by_type=False),
    "heuristic": HeuristicAgent,
    # Every style of `carla.agents.strategic.STYLES` is a bot: adding a style adds a bot.
    **{f"heuristic_{style}": functools.partial(StrategicHeuristic, style) for style in STYLES},
    "heuristic_city_v1": CityHeuristicV1,
    "heuristic_expansion_v1": ExpansionHeuristicV1,
    "heuristic_devcard_v1": DevCardHeuristicV1,
}
TEACHERS = ("heuristic_city", "heuristic_expansion", "heuristic_devcard")
"""Strategy-styled teachers (`carla.agents.strategic`); their archetypes are the suffixes."""
V1_TEACHERS = ("heuristic_city_v1", "heuristic_expansion_v1", "heuristic_devcard_v1")
"""The frozen first-version teachers of the first AlphaCat run (`carla.agents.strategic_v1`)."""
STYLED_BOTS = (*TEACHERS, "heuristic_contest", *V1_TEACHERS)
"""Every styled bot; heuristic_contest races rivals to sites (an opponent, not a teacher)."""
"""Trained checkpoints are agents too: "ppo:<checkpoint path>" (see `policy_agent`)."""

SAMPLED_PREFIX = "ppo-sampled:"
"""Like "ppo:", but the policy samples its actions instead of playing greedily."""
PERTURB_SEPARATOR = "~"
"""`<bot>~<scale>` is a perturbed copy of a bot: each game draws new style parameters around
the bot's own with relative spread `scale` (see `carla.agents.strategic.perturb_style`)."""


def split_perturbation(name: str) -> tuple[str, float]:
    """("bot", scale) of "bot~scale" (scale 0.0 without the suffix)."""
    base, sep, scale = name.partition(PERTURB_SEPARATOR)
    if not sep:
        return name, 0.0
    try:
        value = float(scale)
    except ValueError:
        raise ValueError(f"bad perturbation scale in agent name {name!r}") from None
    if not 0.0 < value <= 1.0:
        raise ValueError(f"perturbation scale must be in (0, 1]: {name!r}")
    return base, value


def perturbable(name: str) -> bool:
    """Whether the registry bot `name` has style parameters `<name>~<scale>` can perturb."""
    factory = AGENTS.get(name)
    target = factory.func if isinstance(factory, functools.partial) else factory
    return bool(getattr(target, "perturbable", False))


def is_agent_name(name: str) -> bool:
    if name.startswith(("ppo:", SAMPLED_PREFIX)):
        return len(name.removeprefix(SAMPLED_PREFIX).removeprefix("ppo:")) > 0
    try:
        base, scale = split_perturbation(name)
    except ValueError:
        return False
    if scale:
        return perturbable(base)
    return name in AGENTS or name in BENCHMARKS


def make_agent(name: str | AgentSpec) -> Agent:
    parameters = {}
    if isinstance(name, AgentSpec):
        parameters = name.parameters
        name = name.implementation
    if name == "external":
        from carla.agents.external import ExternalAgent

        return ExternalAgent(**parameters)
    if name in BENCHMARKS:
        if name.startswith("jsettlers-"):
            if name.endswith("-native"):
                from carla.agents.jsettlers_native.agent import NativeJSettlersAgent

                agent = NativeJSettlersAgent(
                    strategy="fast" if "fast" in name else "smart", **parameters
                )
            else:
                from carla.agents.jsettlers import JSettlersAgent

                agent = JSettlersAgent(strategy="fast" if "fast" in name else "smart", **parameters)
        elif name.startswith("native-"):
            from carla.agents.catanatron.native import NativeCatanatronAgent

            upstream = name.endswith("-upstream")
            if upstream:
                parameters = {"chance": "upstream", **parameters}
            agent = NativeCatanatronAgent(depth=2 if "ab2" in name else 1, **parameters)
        else:
            from carla.agents.catanatron.agent import CatanatronAgent

            agent = CatanatronAgent(algorithm="AB" if name.endswith("ab2") else "F", **parameters)
        agent.name = name
        return agent
    if name.startswith(("ppo:", SAMPLED_PREFIX)):
        from carla.agents.policy_agent import PolicyAgent  # Imports torch; bots stay light.

        sampled = name.startswith(SAMPLED_PREFIX)
        path = name.removeprefix(SAMPLED_PREFIX if sampled else "ppo:")
        agent = PolicyAgent(path, deterministic=not sampled, **parameters)
        agent.name = name
        return agent
    base, scale = split_perturbation(name)
    try:
        factory = AGENTS[base]
    except KeyError:
        raise ValueError(f"unknown agent {name!r}; known: {sorted(AGENTS)}") from None
    if scale and not perturbable(base):
        raise ValueError(f"agent {base!r} has no style parameters to perturb")
    agent = factory(**parameters)
    if scale:
        agent.perturbation = scale
    agent.name = name
    return agent
