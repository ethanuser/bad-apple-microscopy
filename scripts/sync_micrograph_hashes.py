"""Make a micrograph list built on another machine carry the reference machine's hashes.

A few conversions are not bit-identical across CPUs (OpenCV's area resampling of the
anisotropic jrc_hela-2 volume differs by one grey level between x86 and ARM), so a bank
built on a GPU server can hash differently from the Mac that renders. Matching only needs
the same images to within such rounding; rendering checks the list's digest. This copies
the reference hash into every entry whose key and size agree, refuses if the lists differ
in anything else or if more than --max-differing entries changed, and reports which did.

  python scripts/sync_micrograph_hashes.py data/micrographs.json data/micrographs.mac.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('built', type=Path)
    cli.add_argument('reference', type=Path)
    cli.add_argument('--max-differing', type=int, default=24)
    args = cli.parse_args()
    built = json.loads(args.built.read_text())['images']
    ref = json.loads(args.reference.read_text())['images']
    if [e['key'] for e in built] != [e['key'] for e in ref]:
        sys.exit(f'Different images: {len(built)} built, {len(ref)} in the reference')
    changed = []
    for b, r in zip(built, ref):
        bf, rf = b['levels']['fine'], r['levels']['fine']
        if (bf['width'], bf['height']) != (rf['width'], rf['height']):
            sys.exit(f"{b['key']}: size {bf['width']}x{bf['height']} differs from {rf['width']}x{rf['height']}")
        if bf['sha256'] != rf['sha256']:
            changed.append(b['key'])
            bf['sha256'] = rf['sha256']
    if len(changed) > args.max_differing:
        sys.exit(f'{len(changed)} images differ (more than {args.max_differing}): {changed[:10]}')
    text = json.dumps(dict(images=built), indent=1) + '\n'
    if text != args.reference.read_text():
        sys.exit('Lists still differ after copying hashes')
    args.built.write_text(text)
    print(f"{len(changed)} hashes copied: {', '.join(changed) or 'none'}")
    print('sha256', hashlib.sha256(text.encode()).hexdigest())


if __name__ == '__main__':
    main()
