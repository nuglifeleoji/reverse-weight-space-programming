"""Build a standalone, offline English-language viewer from results.json."""
import argparse
import json
from pathlib import Path

TEMPLATE = Path(__file__).with_name('explorer.html')
MARKER = '__RWSP_DATA__'


def build(folder, validation=None):
    folder = Path(folder)
    rows = json.loads((folder / 'results.json').read_text(encoding='utf-8'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('results.json must be a non-empty array')
    if validation is not None:
        from rank_probe import make
        path = Path(validation)
        seed = int((path/'seed.txt').read_text())
        extra = json.loads((path/'results.json').read_text())
        pairs = {}
        for r in extra:
            i = r['index']
            if i not in pairs:
                pairs[i] = make(seed,i)
            example = pairs[i]
            if example['w'].tolist()!=r['w']:
                raise ValueError('validation teacher mismatch')
            r['group'] = r['group'].replace('rank_', 'validation_')
            r['case'] = 'P8-'+r['case']
            r['alt'] = example['alt'].tolist()
            rows.append(r)
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not all(k in row for k in ('case', 'group', 'activation')):
            raise ValueError(f'Row {index} lacks a case, group or activation')
    # JSON inside an inert script is still parsed by the HTML tokenizer. Escaping
    # every '<' prevents even mixed-case closing tags or comment sequences.
    payload = json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    payload = payload.replace('<', r'\u003c')
    template = TEMPLATE.read_text(encoding='utf-8')
    if template.count(MARKER) != 1:
        raise ValueError('Missing or ambiguous data marker in explorer.html')
    dest = folder / 'explorer.html'
    dest.write_text(template.replace(MARKER, payload), encoding='utf-8')
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--validation', type=Path)
    args = parser.parse_args()
    print(build(args.folder,args.validation))
