import hashlib
import unittest
import torch
from torch import nn
from checkpoint import ROOT
from expansion import LAYERS, WIDTH, load_adapter


class ArtifactTest(unittest.TestCase):
    def test_published_adapter(self):
        path = ROOT / 'model/initial.safetensors'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         '081f66590333f2ed1e399f8fe92c43ec94f38eea8e44e16b248afb9129448fbc')
        modules = nn.ModuleDict({str(i): nn.ModuleDict({
            'gate': nn.Linear(4096, WIDTH, bias=False),
            'up': nn.Linear(4096, WIDTH, bias=False),
            'down': nn.Linear(WIDTH, 4096, bias=False)
        }) for i in LAYERS})
        load_adapter(modules, path)
        for layer in modules.values():
            self.assertEqual(torch.count_nonzero(layer.down.weight).item(), 0)
            for w in (layer.gate.weight, layer.up.weight):
                self.assertTrue(torch.isfinite(w).all())
                self.assertTrue((w.norm(dim=1) > 0).all())
