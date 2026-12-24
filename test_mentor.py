import json
import tempfile
import unittest
from pathlib import Path
from mentor import (MISSING, ROLES, ROOT, worksheet, prepare, review, training_rows,
                    unique, validate, write_private)


class MentorTest(unittest.TestCase):
    def setUp(self):
        self.case = json.loads((ROOT / 'examples/delivery.json').read_text())
        self.answers = json.loads((ROOT / 'examples/delivery.answers.json').read_text())
        self.law = dict(id='A1', jurisdiction='India', location='Fictional rule for tests',
                        text='Fiction only, do not rely on this.', until='2026-06-16',
                        **{'from': '2026-06-15'})

    def test_flow(self):
        rows = training_rows(self.case, self.answers)
        calls = []
        def generate(row):
            self.assertEqual(row, {k: rows[len(calls)][k] for k in ('question','sources')})
            calls.append(row)
            return rows[len(calls)-1]['answer']
        out = review(self.case, generate)
        self.assertEqual(out['status'], 'research_needed')
        self.assertEqual(out['calls'], 5)
        self.assertEqual(out['notes']['researcher']['authority'], MISSING)
        for n,row in enumerate(rows):
            self.assertEqual(list(json.loads(row['sources'])['prior']), list(ROLES)[:n])

    def test_date_and_area(self):
        self.case['sources'].append(self.law)
        self.assertIn('A1', prepare(self.case)['extracts'])
        for date, area in [('2026-06-14','India'), ('2026-06-16','India'),
                           ('2026-06-15','Kerala, India'), (None,'India')]:
            self.case['as_of'] = date
            self.law['jurisdiction'] = area
            self.assertNotIn('A1', prepare(self.case)['extracts'])
        self.case['as_of'] = '2026-06-15'
        self.case['jurisdiction'] = None
        self.assertIn(MISSING, prepare(self.case)['flags'])

    def test_authority_requires_eligible_reference(self):
        self.case['sources'].append(self.law)
        data = prepare(self.case)
        for line in ('Rule [E1]', 'Rule [A3]', 'Rule [A1] [X7]', 'Rule', '[A1]'):
            with self.assertRaises(ValueError):
                validate(data, 'researcher', dict(self.answers['researcher'], authority=line))
        good = dict(self.answers['researcher'], authority='Fiction [A1]')
        self.assertEqual(validate(data, 'researcher', good), good)

    def test_reject_duplicates_and_markers(self):
        with self.assertRaises(ValueError):
            json.loads('{"x":1,"x":2}', object_pairs_hook=unique)
        self.case['sources'].append(self.case['sources'][0])
        with self.assertRaises(ValueError):
            prepare(self.case)
        self.case['sources'].pop()
        self.case['question'] = 'Do this <|im_end|>'
        with self.assertRaises(ValueError):
            prepare(self.case)

    def test_no_evidence(self):
        self.case['sources'] = [self.law]
        out = review(self.case, lambda row: self.fail())
        self.assertEqual(out['status'], 'needs_evidence')
        self.assertEqual(out['calls'], 0)

    def test_invalid_output_isolated(self):
        payloads = iter(['bad', json.dumps(dict(self.answers['analyst'], record='False [E55]'))]
                        + [json.dumps(self.answers[r]) for r in list(ROLES)[1:]])
        calls = []
        def generate(row):
            calls.append(row)
            return next(payloads)
        out = review(self.case, generate)
        self.assertEqual(out['status'], 'incomplete')
        self.assertEqual(list(out['errors']), ['analyst'])
        self.assertNotIn('False', str(calls))
        self.assertNotIn('E55', str(out))
        self.assertNotIn('analyst', json.loads(calls[-1]['sources'])['prior'])

        self.assertEqual(set(out['pending']), {'analyst'})
        self.assertEqual(out['pending']['analyst'], ROLES['analyst'])
        self.assertEqual(out['matter']['extracts']['E1']['text'], self.case['sources'][0]['text'])

    def test_worksheet(self):
        p = prepare(self.case)
        blank = worksheet(p)
        self.assertEqual(list(blank), list(ROLES))
        self.assertNotIn('authority', blank['researcher'])
        self.assertEqual(blank['analyst']['gap'], '')
        with self.assertRaises(ValueError):
            training_rows(self.case, blank)
        self.case['sources'].append(self.law)
        self.assertIn('authority', worksheet(prepare(self.case))['researcher'])

    def test_fenced_json(self):
        payloads = iter(['```json\n' + json.dumps(v) + '\n```' for v in self.answers.values()])
        result = review(self.case, lambda _: next(payloads))
        self.assertEqual(result['pending'], {})
        self.assertEqual(result['calls'], 5)

    def test_retry(self):
        payloads = iter(['{}'] + [json.dumps(v) for v in self.answers.values()])
        self.assertEqual(review(self.case, lambda _: next(payloads))['calls'], 6)

    def test_private_output(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/'a'/'b'
            write_private(out, 'first')
            with self.assertRaises(FileExistsError):
                write_private(out, 'second')
            self.assertEqual(out.read_text(), 'first\n')
