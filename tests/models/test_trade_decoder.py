from itertools import product

import numpy as np
import pytest
import torch

from carla.config.schema import ModelConfig, PPOConfig
from carla.engine.actions import Action, ActionType, TradeOffer
from carla.engine.config import EngineConfig
from carla.envs.action_space import HEAD_INDEX, decode_action
from carla.envs.observation import ObservationEncoder
from carla.envs.trade_tokens import offer_tokens, tokens_offer
from carla.models.base import batch_observations
from carla.models.factory import build_policy
from carla.models.trade_decoder import TradeDecoder
from carla.rl.buffer import RolloutBatch
from carla.rl.ppo import PPOLearner
from carla.rl.train import _upgrade_trade_observation
from tests.engine.scenario import give, post_setup_game


def test_offer_codec_is_canonical_and_lossless():
    offer = TradeOffer((2, 0, 1, 0, 0), (0, 1, 0, 0, 2))
    assert tokens_offer(offer_tokens(offer, 4)) == offer
    with pytest.raises(ValueError, match="sorted"):
        tokens_offer((1, 0, 5, 2, 6))
    with pytest.raises(ValueError, match="same resource"):
        tokens_offer((0, 5, 0, 6))


@pytest.mark.parametrize(("cap", "engine_cap"), [(1, 1), (4, 1), (4, 4), (7, -1)])
def test_decoder_samples_legal_offers_and_rescores_exactly(cap, engine_cap):
    torch.manual_seed(18)
    decoder = TradeDecoder(16, cap)
    context = torch.randn(32, 16, requires_grad=True)
    hand = torch.tensor([[2, 1, 0, 3, 1]]).expand(32, -1)
    limit = torch.full((32,), engine_cap)
    for deterministic in (False, True):
        tokens, _ = decoder.sample(context, hand, limit, deterministic)
        score, entropy = decoder.score(context, hand, limit, tokens)
        assert torch.isfinite(score).all() and torch.isfinite(entropy).all()
        for row in tokens.tolist():
            offer = tokens_offer(row[: row.index(6) + 1])
            assert all(g <= h for g, h in zip(offer.give, hand[0].tolist(), strict=True))
            effective_cap = min(cap, engine_cap) if engine_cap > 0 else cap
            assert sum(offer.give) <= effective_cap and sum(offer.receive) <= effective_cap
        (-score.mean()).backward(retain_graph=True)
    assert context.grad is not None and torch.isfinite(context.grad).all()
    assert decoder.output.weight.grad is not None


def test_structured_policy_offer_is_engine_legal_and_hidden_hand_independent():
    game = post_setup_game(config=EngineConfig(allow_domestic_trade=True))
    give(game, 0, (2, 1, 0, 0, 0))
    obs = ObservationEncoder().encode(game, 0)
    policy = build_policy(ModelConfig(hidden_dim=32, mlp_layers=2, trade_decoder="gru"))
    batch = batch_observations([obs] * 32)
    out = policy(batch)
    dist = out.distribution(batch["masks"])
    actions = dist.sample()
    logp = dist.log_prob(actions)
    assert torch.isfinite(logp).all()
    assert torch.isfinite(dist.entropy()).all()
    for row in actions.tolist():
        action = decode_action(row, 0)
        assert game.is_legal(action)
    # Force the type head to propose; opponent hand contents never enter its mask.
    batch["masks"]["type"][:] = False
    batch["masks"]["type"][:, ActionType.PROPOSE_TRADE] = True
    offers = policy(batch).distribution(batch["masks"]).sample()
    assert all(game.is_legal(decode_action(row, 0)) for row in offers.tolist())
    assert (offers[:, HEAD_INDEX["resource"]] == -1).all()
    assert (offers[:, HEAD_INDEX["resource2"]] == -1).all()


def test_trade_entropy_is_available_before_scoring_and_matches_saved_tokens():
    torch.manual_seed(24)
    game = post_setup_game(config=EngineConfig(allow_domestic_trade=True))
    give(game, 0, (2, 1, 0, 0, 0))
    batch = batch_observations([ObservationEncoder().encode(game, 0)] * 8)
    batch["masks"]["type"][:] = False
    batch["masks"]["type"][:, ActionType.PROPOSE_TRADE] = True
    policy = build_policy(ModelConfig(hidden_dim=16, mlp_layers=1, trade_decoder="gru"))
    dist = policy(batch).distribution(batch["masks"])
    standalone_entropy = dist.entropy()
    assert torch.isfinite(standalone_entropy).all()
    assert (standalone_entropy > 0).all()
    standalone_entropy.mean().backward()
    assert policy.trade_decoder.output.weight.grad is not None

    dist = policy(batch).distribution(batch["masks"])
    actions = dist.sample()
    sampled_entropy = dist.entropy()
    dist.log_prob(actions)
    assert torch.allclose(sampled_entropy, dist.entropy(), atol=1e-6)


def test_counteroffer_uses_responder_hand_and_perspective():
    game = post_setup_game(config=EngineConfig(allow_domestic_trade=True))
    give(game, 0, (1, 0, 0, 0, 0))
    game.step(Action(ActionType.PROPOSE_TRADE, trade=TradeOffer((1, 0, 0, 0, 0), (0, 1, 0, 0, 0))))
    responder = game.decision_player
    give(game, responder, (0, 2, 0, 0, 0))
    obs = ObservationEncoder().encode(game, responder)
    assert obs["own_hand_counts"][1] >= 2
    batch = batch_observations([obs] * 12)
    batch["masks"]["type"][:] = False
    batch["masks"]["type"][:, ActionType.PROPOSE_TRADE] = True
    policy = build_policy(ModelConfig(hidden_dim=32, mlp_layers=1, trade_decoder="gru"))
    actions = policy(batch).distribution(batch["masks"]).sample()
    for row in actions.tolist():
        counter = decode_action(row, responder)
        assert game.is_legal(counter)
        assert all(
            g <= h for g, h in zip(counter.trade.give, game.state.hands[responder], strict=True)
        )


def test_ppo_updates_from_saved_trade_tokens():
    game = post_setup_game(config=EngineConfig(allow_domestic_trade=True))
    give(game, 0, (2, 0, 0, 0, 0))
    obs = ObservationEncoder().encode(game, 0)
    obs["masks"]["type"][:] = False
    obs["masks"]["type"][ActionType.PROPOSE_TRADE] = True
    policy = build_policy(ModelConfig(hidden_dim=32, mlp_layers=1, trade_decoder="gru"))
    batch = batch_observations([obs])
    with torch.no_grad():
        output = policy(batch)
        dist = output.distribution(batch["masks"])
        action = dist.sample()
        old_logp = dist.log_prob(action)
    assert game.is_legal(decode_action(action[0].tolist(), 0))
    arrays = {
        key: (
            {k: v.cpu().numpy() for k, v in value.items()}
            if isinstance(value, dict)
            else value.cpu().numpy()
        )
        for key, value in batch.items()
    }
    rollout = RolloutBatch(
        observations=arrays,
        actions=action.numpy(),
        log_probs=old_logp.numpy(),
        values=output.value.numpy(),
        rewards=np.array([1.0], dtype=np.float32),
        dones=np.array([True]),
        last_value=0.0,
    )
    learner = PPOLearner(policy, PPOConfig(epochs=1, minibatch_size=1))
    stats = learner.update([rollout])
    assert np.isfinite(stats["policy_loss"])
    assert policy.trade_decoder.output.weight.grad is not None


def test_one_card_decoder_probability_sums_to_one():
    game = post_setup_game(config=EngineConfig(allow_domestic_trade=True))
    give(game, 0, (1, 1, 1, 1, 1))
    obs = ObservationEncoder().encode(game, 0)
    obs["masks"]["type"][:] = False
    obs["masks"]["type"][ActionType.PROPOSE_TRADE] = True
    policy = build_policy(
        ModelConfig(hidden_dim=32, mlp_layers=1, trade_decoder="gru", max_trade_cards_per_side=1)
    )
    batch = batch_observations([obs] * 20)
    actions = torch.full((20, 12), -1, dtype=torch.long)
    actions[:, 0] = ActionType.PROPOSE_TRADE
    for row, (g, r) in enumerate((g, r) for g in range(5) for r in range(5) if g != r):
        actions[row, 8:] = torch.tensor((g, 5, r, 6))
    scores = policy(batch).distribution(batch["masks"]).log_prob(actions)
    assert torch.logsumexp(scores, 0).item() == pytest.approx(0.0, abs=1e-5)


def test_multi_card_decoder_probability_sums_to_one():
    decoder = TradeDecoder(16, max_cards=2)
    sides = [counts for counts in product(range(3), repeat=5) if 1 <= sum(counts) <= 2]
    offers = [
        TradeOffer(give, receive)
        for give in sides
        for receive in sides
        if not any(g and r for g, r in zip(give, receive, strict=True))
    ]
    tokens = [offer_tokens(offer, 2) for offer in offers]
    padded = torch.tensor([t + (-1,) * (decoder.max_tokens - len(t)) for t in tokens])
    context = torch.randn(1, 16).expand(len(offers), -1)
    hand = torch.full((len(offers), 5), 2)
    limit = torch.full((len(offers),), 2)
    scores, _ = decoder.score(context, hand, limit, padded)
    assert torch.logsumexp(scores, 0).item() == pytest.approx(0.0, abs=1e-5)


def test_offer_observation_ignores_opponent_resource_composition():
    game = post_setup_game(config=EngineConfig(allow_domestic_trade=True))
    give(game, 0, (1, 0, 0, 0, 0))
    game.state.hands[1] = [2, 0, 0, 0, 0]
    before = ObservationEncoder().encode(game, 0)
    game.state.hands[1] = [0, 2, 0, 0, 0]
    after = ObservationEncoder().encode(game, 0)
    for key in before:
        if key == "masks":
            assert all(np.array_equal(before[key][name], after[key][name]) for name in before[key])
        else:
            assert np.array_equal(before[key], after[key]), key


def test_pre_decoder_checkpoint_observation_upgrade_uses_own_hand():
    obs = {"hand": np.asarray([0.2, 0.0, 0.1, 0.0, 0.0], dtype=np.float32)}
    _upgrade_trade_observation(obs, None)
    assert obs["own_hand_counts"].tolist() == [2, 0, 1, 0, 0]
    assert obs["trade_card_limit"].tolist() == [-1]


def test_gnn_uses_same_trade_decoder_contract():
    game = post_setup_game(config=EngineConfig(allow_domestic_trade=True))
    give(game, 0, (2, 0, 0, 0, 0))
    obs = ObservationEncoder().encode(game, 0)
    obs["masks"]["type"][:] = False
    obs["masks"]["type"][ActionType.PROPOSE_TRADE] = True
    batch = batch_observations([obs, obs])
    policy = build_policy(
        ModelConfig(encoder="gnn", hidden_dim=32, gnn_layers=1, trade_decoder="gru")
    )
    distribution = policy(batch).distribution(batch["masks"])
    actions = distribution.sample()
    assert all(game.is_legal(decode_action(row, 0)) for row in actions.tolist())
    assert torch.isfinite(distribution.log_prob(actions)).all()


def _counts(offer: TradeOffer) -> list[int]:
    return [*offer.give, *offer.receive]


def test_decoder_never_repeats_forbidden_offers_and_rescores_exactly():
    from carla.envs.trade_tokens import all_offers

    torch.manual_seed(5)
    decoder = TradeDecoder(16, 4)
    hand = torch.tensor([[1, 1, 0, 0, 0]]).expand(256, -1)
    limit = torch.full((256,), 1)
    # with this hand and a one-card cap there are 8 offers; forbid all but one of them
    legal = [
        o for o in all_offers(4) if sum(o.give) == sum(o.receive) == 1 and o.give[0] + o.give[1]
    ]
    assert len(legal) == 8
    keep = legal[3]
    forbidden = torch.tensor([_counts(o) for o in legal if o != keep]).expand(256, -1, -1)
    context = torch.randn(256, 16)
    tokens, _ = decoder.sample(context, hand, limit, forbidden=forbidden)
    for row in tokens.tolist():
        assert tokens_offer(row[: row.index(6) + 1]) == keep
    score, _ = decoder.score(context, hand, limit, tokens, forbidden=forbidden)
    assert torch.allclose(score, torch.zeros_like(score), atol=1e-5)  # the only choice left

    # a few forbidden offers: never sampled, and rescoring matches the sampled log-probability
    hand = torch.tensor([[2, 1, 0, 3, 1]]).expand(256, -1)
    limit = torch.full((256,), 4)
    some = [
        TradeOffer((1, 0, 0, 0, 0), (0, 0, 1, 0, 0)),
        TradeOffer((0, 0, 0, 1, 0), (0, 1, 0, 0, 0)),
    ]
    forbidden = torch.tensor([_counts(o) for o in some] + [[0] * 10]).expand(256, -1, -1)
    tokens, _ = decoder.sample(context, hand, limit, forbidden=forbidden)
    sampled = decoder.last_sample_logp.clone()
    offers = {tokens_offer(r[: r.index(6) + 1]) for r in tokens.tolist()}
    assert offers.isdisjoint(some)
    score, _ = decoder.score(context, hand, limit, tokens, forbidden=forbidden)
    assert torch.allclose(score, sampled, atol=1e-5)


def test_decoder_without_forbidden_offers_is_unchanged():
    torch.manual_seed(6)
    decoder = TradeDecoder(16, 4)
    context = torch.randn(64, 16)
    hand = torch.tensor([[2, 1, 0, 3, 1]]).expand(64, -1)
    limit = torch.full((64,), 4)
    tokens, _ = decoder.sample(context, hand, limit)
    plain, plain_entropy = decoder.score(context, hand, limit, tokens)
    empty = torch.zeros((64, 3, 10), dtype=torch.long)
    masked, masked_entropy = decoder.score(context, hand, limit, tokens, forbidden=empty)
    assert torch.equal(plain, masked) and torch.equal(plain_entropy, masked_entropy)


def test_policy_respects_the_no_repeat_rule_end_to_end():
    from carla.envs.observation import offer_memory

    rules = EngineConfig(allow_domestic_trade=True, forbid_repeat_offers=True)
    game = post_setup_game(config=rules)
    give(game, 0, (1, 1, 0, 0, 0))
    first = TradeOffer((1, 0, 0, 0, 0), (0, 1, 0, 0, 0))
    game.step(Action(ActionType.PROPOSE_TRADE, trade=first))
    while game.state.decision_player != 0:
        game.step(Action(ActionType.REJECT_TRADE))
    game.step(Action(ActionType.CANCEL_TRADE))
    encoder = ObservationEncoder(offer_memory=offer_memory(rules))
    obs = encoder.encode(game, 0)
    assert obs["trade_offers_made"].shape == (3, 10)
    assert obs["trade_offers_made"][0].tolist() == _counts(first)
    assert encoder.observation_space()["trade_offers_made"].shape == (3, 10)
    policy = build_policy(ModelConfig(hidden_dim=32, mlp_layers=2, trade_decoder="gru"))
    batch = batch_observations([obs] * 256)
    batch["masks"]["type"][:] = False
    batch["masks"]["type"][:, ActionType.PROPOSE_TRADE] = True
    dist = policy(batch).distribution(batch["masks"])
    actions = dist.sample()
    assert torch.isfinite(dist.log_prob(actions)).all()
    for row in actions.tolist():
        action = decode_action(row, 0)
        assert action.trade != first and game.is_legal(action)
