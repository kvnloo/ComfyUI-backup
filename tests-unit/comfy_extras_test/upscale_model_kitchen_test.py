import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras import nodes_upscale_model as nodes  # noqa: E402


class KitchenStub:
    def __init__(self):
        self.calls = 0

    def fp16_conv3d(self, x, weight, bias, residual, stride):
        assert weight.shape[0] % 8 == 0
        self.calls += 1
        return torch.nn.functional.conv3d(x, weight, bias, stride=stride)


@pytest.fixture
def kitchen(monkeypatch):
    stub = KitchenStub()
    monkeypatch.setattr(nodes.comfy.quant_ops, "ck", stub, raising=False)
    return stub


@pytest.mark.parametrize("memory_format", [torch.contiguous_format, torch.channels_last])
@pytest.mark.parametrize("out_channels,stride,padding,bias", [(3, 1, 1, True), (8, 2, (0, 1), False)])
def test_kitchen_conv_matches_conv2d(kitchen, memory_format, out_channels, stride, padding, bias):
    conv = torch.nn.Conv2d(4, out_channels, 3, stride, padding, bias=bias).half()
    x = torch.randn(1, 4, 258, 260, dtype=torch.float16).to(memory_format=memory_format)
    expected = conv(x)
    conv.__class__ = nodes.KitchenConv2d
    out = conv(x)
    assert kitchen.calls == 1
    assert out.is_contiguous(memory_format=memory_format)
    assert torch.allclose(out, expected, atol=1e-2)


@pytest.mark.parametrize("kwargs,size", [({}, 64), ({"groups": 2}, 160), ({"dilation": 2}, 160), ({"padding": "same"}, 160), ({"padding": 1, "padding_mode": "reflect"}, 160)])
def test_unsupported_convs_stay_on_torch(kitchen, kwargs, size):
    conv = torch.nn.Conv2d(4, 4, 3, **kwargs).half()
    x = torch.randn(1, 4, size, size, dtype=torch.float16)
    expected = conv(x)
    conv.__class__ = nodes.KitchenConv2d
    assert torch.equal(conv(x), expected)
    assert kitchen.calls == 0


def test_weights_and_classes_are_restored_after_an_error():
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.BatchNorm2d(8))
    before = dict(model.state_dict(keep_vars=True))
    with pytest.raises(RuntimeError):
        with nodes.fp16_kitchen_convs(model):
            assert model[0].weight.dtype == model[1].running_mean.dtype == torch.float16
            assert type(model[0]) is nodes.KitchenConv2d
            raise RuntimeError
    after = model.state_dict(keep_vars=True)
    assert all(after[k] is v for k, v in before.items())
    assert type(model[0]) is torch.nn.Conv2d
