"""Prepare blinded writing samples and summarize one independent scorecard per run."""
import argparse
import json
import math
import secrets
from pathlib import Path
from mentor import clean, unique, write_private

GROUPS = ('junior', 'assisted', 'experienced')
CRITERIA = ('issue_spotting', 'source_support', 'fact_discipline', 'strategy',
            'counterarguments', 'clarity')


def blind(entries):
    if set(entries) != set(GROUPS):
        raise ValueError('Supply one submission from each group')
    order = list(GROUPS)
    secrets.SystemRandom().shuffle(order)
    assignment, items, blank = {}, {}, {}
    for label, group in zip('ABC', order):
        minutes = entries[group]['minutes']
        if type(minutes) not in (int, float) or not math.isfinite(minutes) or minutes <= 0:
            raise ValueError('Minutes must be positive')
        items[label] = clean(entries[group]['text'])
        assignment[label] = {'group': group, 'minutes': minutes}
        blank[label] = {k: None for k in (*CRITERIA, 'critical_errors')}
    return assignment, items, blank


def score(key, grades):
    if set(key) != set('ABC') or set(grades) != set(key) or {a['group'] for a in key.values()} != set(GROUPS):
        raise ValueError('Labels or groups differ')
    output = {}
    for label, row in grades.items():
        if set(row) != set(CRITERIA) | {'critical_errors'}:
            raise ValueError('Incorrect scorecard fields')
        if any(type(row[c]) != int or not 0 <= row[c] <= 4 for c in CRITERIA):
            raise ValueError('Each score must be an integer from 0 to 4')
        if type(row['critical_errors']) != int or row['critical_errors'] < 0:
            raise ValueError('Count critical errors separately')
        output[key[label]['group']] = {
            'points_out_of_24': sum(row[c] for c in CRITERIA),
            'minutes': key[label]['minutes'], **row}
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['blind','score'])
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--folder', required=True, type=Path)
    args = p.parse_args()
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)
    data = read(args.input)
    if args.action == 'blind':
        key, samples, grades = blind(data)
        args.folder.mkdir(parents=True, mode=0o700, exist_ok=False)
        for filename, content in [('private-key',key),('samples',samples),('blank',grades)]:
            write_private(args.folder/(filename+'.json'), json.dumps(content, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(score(read(args.folder/'private-key.json'), data), indent=2))


if __name__ == '__main__':
    main()
