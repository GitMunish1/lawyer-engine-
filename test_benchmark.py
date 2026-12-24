import unittest
from benchmark import blind, score, GROUPS, CRITERIA


class BlindReviewTest(unittest.TestCase):
    def test_blind_and_grade(self):
        key, items, blank = blind({g: dict(text='A case memo', minutes=i+1) for i,g in enumerate(GROUPS)})
        self.assertEqual(set(items), set('ABC'))
        self.assertEqual(set(items.values()), {'A case memo'})
        with self.assertRaises(ValueError):
            score(key, blank)
        for row in blank.values():
            row.update({k: 3 for k in CRITERIA}, critical_errors=1)
        result = score(key, blank)
        self.assertEqual(result['assisted']['points_out_of_24'], 18)
        self.assertEqual(result['experienced']['minutes'], 3)
        self.assertEqual(result['junior']['critical_errors'], 1)
        blank['A']['strategy'] = 5
        with self.assertRaises(ValueError):
            score(key, blank)
