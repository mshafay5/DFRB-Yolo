import copy

import pytest
import torch
import yaml
from ultralytics.nn.tasks import DetectionModel

from dfrb_yolo import DFRB
from dfrb_yolo.model import VARIANTS, model_config, transfer_weights


def build(config, nc=3):
    return DetectionModel(copy.deepcopy(config), nc=nc, verbose=False)


@pytest.fixture(scope="module")
def baseline():
    torch.manual_seed(0)
    return build("yolo11m.yaml").eval()


@pytest.mark.parametrize("ratio, split", [(0.75, (48, 16)), (0.5, (32, 32)), (1.0, (64, 0)), (0.0, (0, 64))])
def test_block_splits_channels_and_starts_as_identity(ratio, split):
    block = DFRB(64, ratio)
    x = torch.randn(2, 64, 16, 16)
    assert block.split == split
    assert torch.equal(block(x), x)
    assert torch.allclose(block.gamma, torch.full_like(block.gamma, 1e-3))


def test_block_learns_away_from_identity():
    torch.manual_seed(0)
    block = DFRB(32)
    x, target = torch.randn(4, 32, 8, 8), torch.randn(4, 32, 8, 8)
    optimizer = torch.optim.SGD(block.parameters(), lr=1.0)
    for _ in range(3):
        optimizer.zero_grad()
        (block(x) - target).square().mean().backward()
        optimizer.step()
    assert not torch.allclose(block(x), x)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in block.parameters())


@pytest.mark.parametrize("arguments", [{"local_ratio": 1.5}, {"kernel_size": 8}])
def test_block_rejects_invalid_settings(arguments):
    with pytest.raises(ValueError):
        DFRB(64, **arguments)


def test_committed_config_is_the_proposed_model(request):
    path = request.config.rootpath / "configs/models/dfrb-yolo11m.yaml"
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == model_config("full")


def test_blocks_follow_the_p3_and_p4_neck_stages_and_feed_the_head():
    model = build(model_config("full"))
    blocks = {i: layer for i, layer in enumerate(model.model) if isinstance(layer, DFRB)}
    assert {i: (b.split, b.wide[0].conv.kernel_size) for i, b in blocks.items()} == {
        17: ((192, 64), (9, 9)),
        21: ((256, 256), (9, 9)),
    }
    assert model.model[-1].f == [17, 21, 24]


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_keeps_all_baseline_weights_and_outputs(variant, baseline):
    model = build(model_config(variant)).eval()
    assert transfer_weights(model, baseline) == len(baseline.state_dict())
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x)[0], baseline(x)[0], atol=1e-4)


def test_fusing_keeps_the_output_and_leaves_one_local_convolution():
    torch.manual_seed(0)
    model = build(model_config("full"))
    for layer in model.model:
        if isinstance(layer, DFRB):
            torch.nn.init.normal_(layer.project.conv.weight, std=0.1)
            torch.nn.init.constant_(layer.gamma, 1.0)
    model.train()
    with torch.no_grad():
        for _ in range(2):  # give the BN layers non-trivial statistics
            model(torch.rand(2, 3, 64, 64))
    model.eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        before = model(x)[0].clone()
        model.fuse(verbose=False)
        after = model(x)[0]
    assert torch.allclose(before, after, rtol=1e-3, atol=1e-2)
    local = model.model[17].local[0]
    assert [type(m).__name__ for m in local.modules() if hasattr(m, "kernel_size")] == ["Conv2d"]
