import numpy as np
import pytest
import torch

from mres.data import rubric
from mres.loss import ScorePrototypes
from mres.metrics import qwk, report
from mres.model import EssayScorer


@pytest.mark.parametrize("stage,blocks", [("m1", 4), ("m2", 7), ("m3", 10), ("m4", 10)])
def test_stage_shapes_and_two_key_attention(stage, blocks):
    torch.manual_seed(4)
    groups = rubric("p3", "experiment")
    model = EssayScorer(16, [16, 8, 4, 8], 4, groups, 0.0, stage)
    inputs = {t: torch.randn(6, 16) for group in groups for t in group}
    logits, features = model(inputs)
    assert logits.shape == (6, 4) and features.shape == (6, 16 * blocks)
    if stage in {"m3", "m4"}:
        logits.sum().backward()
        assert len(model.heterogeneous_encoder.relation_processors) == 3
        for block in model.heterogeneous_encoder.relation_processors:
            weights = block.attention.attention_weights
            assert weights.shape == (6, 2)
            torch.testing.assert_close(weights.sum(-1), torch.ones(6))
            assert block.attention.query_linear.weight.grad.abs().sum() > 0


def test_trait_readout():
    groups = rubric("p3", "experiment")
    model = EssayScorer(8, [8, 4, 2, 4], 4, groups, 0.0, target="content")
    x = {t: torch.randn(4, 8) for group in groups for t in group}
    _, z = model(x)
    assert model.pair_indices == [1, 2]
    assert z.shape == (4, 32)
    torch.testing.assert_close(z[:, :8], x["content"])


def test_prototypes_and_gradients():
    train = torch.tensor([[0.0, 1.0], [0.0, 3.0], [1.0, 0.0]], requires_grad=True)
    bank = ScorePrototypes(train, torch.tensor([0, 0, 1]))
    torch.testing.assert_close(bank.means[0], torch.tensor([0.0, 2.0]))
    z = torch.tensor([[0.0, 1.0]], requires_grad=True)
    loss = bank.loss(z, torch.tensor([0]), 5.0, 10.0)
    assert loss.item() == pytest.approx(5 / (1 + np.sqrt(2)), abs=1e-5)
    loss.backward()
    assert train.grad is None and z.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="distinct"):
        ScorePrototypes(train, torch.zeros(3, dtype=torch.long))


def test_qwk_and_categories():
    truth = np.array([0, 1, 2, 3])
    pred = np.array([0, 1, 3, 2])
    assert qwk(truth, truth, (0, 3)) == 1
    assert qwk(truth, pred, (0, 3)) == pytest.approx(0.8)
    assert qwk(truth[:1], truth[:1], (0, 3)) is None
    scores = report(truth, pred, (0, 3), np.array(["C1", "C1", "C2", "C2"]))
    assert scores["categories"]["C2"]["qwk"] == -1.0
