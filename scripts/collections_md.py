"""Write docs/collections.md: every slide collection in a sources file, with its slide
count, stains, licence and source DOI, for the credits."""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(path):
    slides = json.loads(Path(path).read_text())['slides']
    rows = defaultdict(lambda: dict(n=0, stains=set(), licences=set(), dois=set()))
    for s in slides:
        r = rows[s.get('collection') or 'gtex']
        r['n'] += 1
        r['stains'].add((s.get('stain') or 'H&E').split(':')[0])
        r['licences'].add(s.get('licence', ''))
        if s.get('doi'):
            r['dois'].add(s['doi'])
    out = ['# Slide collections', '',
           f'Whole-slide images in `{Path(path).name}`, from the NCI Imaging Data Commons. Cite each collection by its DOI.', '',
           '| Collection | Slides | Stains | Licence | Source DOI |', '|---|---:|---|---|---|']
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]['n']):
        dois = ' '.join(f'[{d}](https://doi.org/{d})' for d in sorted(r['dois']))
        out.append(f"| {name.upper().replace('_', '-')} | {r['n']} | {', '.join(sorted(r['stains']))} | "
                   f"{', '.join(sorted(r['licences']))} | {dois} |")
    (ROOT/'docs'/'collections.md').write_text('\n'.join(out) + '\n')
    print(f'{len(rows)} collections, {len(slides)} slides')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT/'sources.json')
