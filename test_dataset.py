import json
import unittest
from dataset import build, load
from mentor import ROLES


class CorpusTest(unittest.TestCase):
    def setUp(self):
        self.records = load()

    def test_split_and_teacher_forcing(self):
        parts, index = build(self.records)
        self.assertEqual([len(x) for x in parts.values()], [35, 10, 10])
        self.assertEqual(len(index), 11)
        for split, rows in parts.items():
            for n, row in enumerate(rows):
                packet = json.loads(row["sources"])
                self.assertEqual(list(packet['prior']), list(ROLES)[:n % 5])
                for record in self.records:
                    if record["split"] != split:
                        self.assertNotIn(record["case"]["question"], row["sources"])

    def test_leak(self):
        self.records[-1]["source"]["sha256"] = self.records[0]["source"]["sha256"]
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            build(self.records)

    def test_bad_reference(self):
        self.records[0]["answers"]["advocate"]["risk"] = "Unknown source [A99]"
        with self.assertRaises(ValueError):
            build(self.records)

    def test_approval(self):
        parts, index = build(self.records, approvals={})
        self.assertFalse(any(parts.values()))
        signoff = {index[0]['id']:dict(sha256=index[0]['sha256'], reviewer='test-only', approved=True)}
        self.assertEqual(len(build(self.records, approvals=signoff)[0]['train']), 5)
        self.records[0]['case']['question'] += ' Changed.'
        with self.assertRaisesRegex(ValueError, 'Stale'):
            build(self.records, approvals=signoff)
