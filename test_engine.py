import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from checkpoint import ROOT, verify
from expansion import install, load_adapter
from lawyer import example, train, draft


class ToyTokenizer:
    eos_token_id = 2

    def apply_chat_template(self, messages, **kwargs):
        return 'prompt'

    def convert_tokens_to_ids(self, text):
        return 3

    def encode(self, text, **kwargs):
        return [6, 7] if text == 'prompt' else [10, 12]

    def decode(self, ids, **kwargs):
        return ids.tolist()


class EngineTest(unittest.TestCase):
    def test_real_dimensions(self):
        config = Qwen3_5Config.from_pretrained(ROOT/'model', local_files_only=True)
        with torch.device('meta'):
            net = Qwen3_5ForConditionalGeneration(config)
            adapter = install(net)
        self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad), 3145728)
        self.assertEqual(len(adapter), 4)

    def test_train_reload(self):
        torch.manual_seed(10)
        config = Qwen3_5Config(
            text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                             head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16,
                             linear_num_value_heads=2, linear_num_key_heads=1,
                             layer_types=['linear_attention', 'full_attention'],
                             rope_parameters={'rope_type':'default','rope_theta':10000.,
                                              'mrope_section':[2,1,1],'partial_rotary_factor':0.5},
                             eos_token_id=2, pad_token_id=0),
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=64,
                               num_heads=2, out_hidden_size=32, num_position_embeddings=16))
        m = Qwen3_5ForConditionalGeneration(config).eval()
        ids = torch.tensor([[6, 7, 10]])
        def logits():
            with torch.no_grad():
                return m(ids, use_cache=False).logits.clone()
        start = logits()
        old = [(p, p.detach().clone()) for p in m.parameters()]
        adapter = install(m, {'1':[1, 4, 8, 12]})
        self.assertTrue(torch.equal(start, logits()))
        with self.assertRaises(ValueError):
            install(m, {'1':[1]})
        tok = ToyTokenizer()
        row = dict(question='What evidence is missing?', answer='The signed receipt.')
        self.assertEqual(example(tok, row, 5)[1].tolist(), [[-100,-100,10,12,3]])
        with self.assertRaises(ValueError):
            example(tok, row, 4)
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(output=Path(root)/'x.safetensors', lr=0.01, limit=8)
            train(m, adapter, tok, [row]*3, args)
            m.eval()
            end = logits()
            self.assertFalse(torch.equal(start, end))
            self.assertTrue(all(torch.equal(p, v) for p,v in old))
            with torch.no_grad():
                for p in adapter.parameters():
                    p.zero_()
            self.assertTrue(torch.equal(start, logits()))
            load_adapter(adapter, args.output)
            self.assertTrue(torch.equal(end, logits()))
            self.assertTrue(draft(m, tok, row, 8, 2))
            with self.assertRaises(ValueError):
                verify(root)


if __name__ == '__main__':
    unittest.main()
