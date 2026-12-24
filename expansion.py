"""A reversible widening of the final four Qwen3.5 language SwiGLUs."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from checkpoint import ROOT, REVISION

LAYERS = (28, 29, 30, 31)
WIDTH = 64
MANIFEST = ROOT / 'model/expansion.json'


class WidenedMLP(nn.Module):
    """Parallel SwiGLU equals appending rows to gate/up and columns to down."""
    def __init__(self, original, rows):
        super().__init__()
        gate = original.gate_proj.weight
        up = original.up_proj.weight
        if len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= len(gate):
            raise ValueError('Bad neuron indices')
        self.original = original.requires_grad_(False)
        self.extra = nn.ModuleDict({
            'gate': nn.Linear(gate.size(1), len(rows), bias=False, device=gate.device),
            'up': nn.Linear(gate.size(1), len(rows), bias=False, device=gate.device),
            'down': nn.Linear(len(rows), gate.size(1), bias=False, device=gate.device)
        }).float()
        with torch.no_grad():
            self.extra.gate.weight.copy_(gate[rows])
            self.extra.up.weight.copy_(up[rows])
            self.extra.down.weight.zero_()

    def forward(self, x):
        y = self.original(x)
        v = x.float()
        delta = self.extra.down(F.silu(self.extra.gate(v)) * self.extra.up(v))
        return y + delta.to(y.dtype)


def install(model, indices=None):
    if indices is None:
        recipe = json.loads(MANIFEST.read_text())
        if recipe['revision'] != REVISION:
            raise ValueError('Adapter revision mismatch')
        indices = recipe['rows']
        if set(map(int, indices)) != set(LAYERS):
            raise ValueError('Wrong layers')
        for k, rows in indices.items():
            block = model.model.language_model.layers[int(k)].mlp
            if tuple(block.gate_proj.weight.shape) != (12288, 4096) or len(rows) != WIDTH:
                raise ValueError('Unexpected model or adapter width')
    layers = model.model.language_model.layers
    if any(isinstance(layers[int(k)].mlp, WidenedMLP) for k in indices):
        raise ValueError('Already installed')
    model.requires_grad_(False)
    trainable = nn.ModuleDict()
    for k, rows in indices.items():
        block = layers[int(k)]
        block.mlp = WidenedMLP(block.mlp, rows)
        trainable[str(k)] = block.mlp.extra
    return trainable


def save_adapter(adapter, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    save_file(adapter.state_dict(), str(path), metadata={'revision': REVISION, 'format': 'lawyer-v1'})


def load_adapter(adapter, path):
    with safe_open(str(path), framework='pt', device='cpu') as f:
        meta = f.metadata() or {}
        if meta.get('revision') != REVISION or meta.get('format') != 'lawyer-v1':
            raise ValueError('Wrong checkpoint')
        adapter.load_state_dict({k: f.get_tensor(k) for k in f.keys()}, strict=True)
