"""Inspect original projections and test widening on the real selected MLPs."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from safetensors import safe_open
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP, Qwen3_5TextConfig
from checkpoint import ROOT, REVISION, verify
from expansion import WidenedMLP, LAYERS, WIDTH, MANIFEST, save_adapter


def read_layer(folder, i):
    index = json.loads((ROOT / 'model/model.safetensors.index.json').read_text())
    prefix = f'model.language_model.layers.{i}.mlp.'
    state = {}
    for key, name in index['weight_map'].items():
        if key.startswith(prefix):
            with safe_open(str(folder / name), framework='pt') as f:
                state[key[len(prefix):]] = f.get_tensor(key)
    return state


def check(loader, write=False, output=None):
    torch.manual_seed(42)
    config = Qwen3_5TextConfig(**json.loads((ROOT/'model/config.json').read_text())['text_config'])
    report = {'revision': REVISION, 'width': WIDTH, 'rows': {}, 'source_sha256': {}}
    adapter = nn.ModuleDict()
    for i in LAYERS:
        raw = loader(i)
        with torch.device('meta'):
            mlp = Qwen3_5MLP(config, config.intermediate_size)
        mlp.load_state_dict(raw, assign=True, strict=True)
        for key, t in raw.items():
            if not torch.isfinite(t).all():
                raise ValueError('Non-finite input')
            report['source_sha256'][f'{i}.{key}'] = hashlib.sha256(t.view(torch.uint8).numpy()).hexdigest()
        # Rank by the norm of each original output column. No domain labels used.
        norms = mlp.down_proj.weight.double().square().sum(dim=0)
        rows = torch.argsort(norms, descending=True, stable=True)[:WIDTH].tolist()
        report['rows'][str(i)] = rows
        wide = WidenedMLP(mlp, rows)
        x = torch.randn(2, 8, config.hidden_size).bfloat16()
        before = mlp(x)
        after = wide(x)
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        after.float().square().mean().backward()
        g = wide.extra.down.weight.grad
        if not torch.isfinite(g).all() or g.abs().sum() == 0:
            raise RuntimeError('No usable gradient')
        adapter[str(i)] = wide.extra
        print(f'Layer {i}: identical initial output, down gradient norm {g.norm().item():.6g}')
    if write:
        MANIFEST.write_text(json.dumps(report, indent=2) + '\n')
    elif report != json.loads(MANIFEST.read_text()):
        raise ValueError('Source tensors or selected rows differ')
    if output:
        save_adapter(adapter, output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=ROOT/'weights')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    verify(args.folder)
    check(lambda i: read_layer(args.folder, i), output=args.output)
