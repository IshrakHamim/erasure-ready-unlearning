"""Per-image inference cost (MACs) and parameters of the backbones, for comparison with the CIFAR ResNet-18 used by
recent unlearning benchmarks (3x3 stem, no max-pool; torchvision resnet18). CPU, analytic (torch FlopCounterMode).
Writes results/raw/cifar10__modelcost__v1__del-none__s0.json.  Usage: .venv/bin/python -m src.model_cost
"""
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode
from torchvision.models import resnet18

from src import common as C
from src.system import Specialist


def macs(m):
    m.eval()
    with FlopCounterMode(display=False) as f:
        m(torch.randn(1, 3, 32, 32))
    return f.get_total_flops() / 2


def main():
    out = {}
    for w in (1, 4):
        s = Specialist(0, 99, 3, w)
        for k in range(10):
            s.head.add_class(k, 0)
        out[f"resnet20x{w}"] = {"params": sum(p.numel() for p in s.parameters()), "macs": macs(s)}
    r = resnet18(num_classes=10); r.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False); r.maxpool = nn.Identity()
    out["resnet18_cifar"] = {"params": sum(p.numel() for p in r.parameters()), "macs": macs(r)}
    C.write_result(C.exp_id("cifar10", "modelcost", "v1", None, 0), out)
    print(out)


if __name__ == "__main__":
    main()
