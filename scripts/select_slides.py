"""Choose whole-slide images from the IDC index and pin them in a sources file.

Slides are grouped by collection, anatomic site and stain. For each group a seeded draw
of candidates is ranked by the share of the overview that holds tissue, and the best are
pinned. Only public study IDs, the coded anatomic site, the stain and image geometry are
recorded: no demographics and no free-text pathology notes.

Examples:
  # GTEx normal tissue, H&E (the original bank)
  python scripts/select_slides.py --collections gtex --per-group 1
  # More tumours added to the pinned bank (sources-diverse.json was built this way, in steps)
  python scripts/select_slides.py --collections 'tcga_*' 'cptac_*' --kinds he --per-group 6 \\
      --append sources-diverse.json --out sources-diverse.json
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import fnmatch
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathapple.slides import decode_level, tissue_mask  # noqa: E402

BUCKET = 'https://idc-open-data.s3.amazonaws.com'
# Genital organs are left out of the bank entirely, as the MRI/CT edition crops the
# pelvis: no genital imagery, even microscopic.
EXCLUDED_SITES = {'Testis', 'Testes', 'Vagina', 'Vulva', 'Penis', 'Scrotum', 'Epididymis'}
EXCLUDED_COLLECTIONS = {'tcga_tgct'}
# Fine level: the one nearest 2 µm between 0.8 and 2.6 µm; overview: nearest 8 µm
# between 3 and 10 µm (planes from overviews finer than 6 µm are halved when prepared).
FINE_UM, OVERVIEW_UM = (.8, 2.6, 2.), (3., 10., 8.)


def stain_label(substances):
    """Readable stain name from the coded staining substances, and its kind."""
    names = [str(s) for s in (substances if substances is not None else [])]
    text = ' '.join(names).lower()
    if not names:
        return None, None
    if 'eosin' in text:
        return 'H&E', 'he'
    if any(k in text for k in ('alexa', 'efluor', 'hoechst', 'dapi', 'conjugate')):
        return None, 'fluorescence'
    if 'giemsa' in text:
        return ('May-Grünwald Giemsa' if 'grunwald' in text else 'Giemsa and Wright'), 'giemsa'
    if 'eber' in text or 'probe' in text:
        return 'In situ hybridisation: EBER', 'ish'
    antigens = [re.sub(r'\s*(Ag Immune stain|Immune stain|Monoclonal Antibody|Antibody|protein)\b.*', '', n,
                       flags=re.I).strip() for n in names if n.lower() != 'hematoxylin']
    antigens = [a for a in antigens if a]
    if antigens:
        return 'Immunohistochemistry: ' + ', '.join(sorted(set(antigens))), 'ihc'
    return None, None


def tissue_share(path):
    try:
        return float(tissue_mask(decode_level(Path(path).read_bytes())).mean())
    except Exception:
        return None


def nearest(levels, lo, hi, target, max_bytes=None):
    um = levels.PixelSpacing_0 * 1000
    pick = levels[(um >= lo) & (um <= hi)]
    if max_bytes:
        pick = pick[pick.instance_size <= max_bytes]
    if pick.empty:
        return None
    return pick.iloc[int(np.argmin(np.abs(pick.PixelSpacing_0.to_numpy()*1000 - target)))]


def get(job):
    url, path = job
    part = path.with_suffix('.part')
    ok = subprocess.run(['curl', '-fsSL', '--retry', '5', '--retry-all-errors', '-o', str(part), url]).returncode == 0
    if ok:
        part.replace(path)
    else:
        part.unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--collections', nargs='+', default=['gtex'], help='IDC collection ids; globs allowed')
    cli.add_argument('--exclude', nargs='*', default=['cmb_*'],
                     help='collections to skip; the Cancer Moonshot Biobank slides are 1 to 5 GB each')
    cli.add_argument('--kinds', nargs='+', default=['he'], help='he, ihc, giemsa, ish')
    cli.add_argument('--per-group', type=int, default=1)
    cli.add_argument('--candidates', type=int, default=4, help='candidates drawn per pinned slide')
    cli.add_argument('--tissues', nargs='*')
    cli.add_argument('--max-fine-mb', type=float, default=150)
    cli.add_argument('--max-overview-mb', type=float, default=30)
    cli.add_argument('--seed', type=int, default=1513)
    cli.add_argument('--append', type=Path, help='keep the slides of this sources file and add to them')
    cli.add_argument('--out', type=Path, default=ROOT/'sources.json')
    args = cli.parse_args()
    from idc_index import IDCClient
    c = IDCClient()
    c.fetch_index('sm_index')
    c.fetch_index('sm_instance_index')
    index = c.index
    wanted = sorted({k for k in index.collection_id.unique()
                     if any(fnmatch.fnmatch(k, p) for p in args.collections)
                     and not any(fnmatch.fnmatch(k, p) for p in args.exclude)} - EXCLUDED_COLLECTIONS)
    series = index[index.collection_id.isin(wanted)][
        ['SeriesInstanceUID', 'crdc_series_uuid', 'PatientID', 'collection_id', 'license_short_name', 'source_DOI']]
    sm = c.sm_index.merge(series, on='SeriesInstanceUID')
    labels = sm.staining_usingSubstance_CodeMeaning.map(stain_label)
    sm['stain'], sm['kind'] = labels.map(lambda t: t[0]), labels.map(lambda t: t[1])
    sm['site'] = sm.primaryAnatomicStructure_CodeMeaning.astype(str)
    sm = sm[sm.kind.isin(args.kinds) & ~sm.site.isin(EXCLUDED_SITES) & ~sm.site.isin(('nan', 'None'))]
    if args.tissues:
        sm = sm[sm.site.isin(args.tissues)]
    keep = set(sm.SeriesInstanceUID)
    inst = c.sm_instance_index
    inst = inst[inst.SeriesInstanceUID.isin(keep) & inst.ImageType.map(lambda t: 'VOLUME' in t)]
    by_series = {k: g for k, g in inst.groupby('SeriesInstanceUID')}
    rng = np.random.default_rng(args.seed)
    cache = ROOT/'assets'/'_select'
    cache.mkdir(parents=True, exist_ok=True)
    old = json.loads(args.append.read_text()) if args.append else {}
    pinned = list(old.get('slides', []))
    taken = {s['key'] for s in pinned}
    groups = sm.sort_values('ContainerIdentifier').groupby(['collection_id', 'site', 'stain'], sort=True)
    print(f'{len(wanted)} collections, {len(sm)} slides in {groups.ngroups} groups', flush=True)
    # Draw every group's candidates first, then download and score them all at once.
    drawn = []
    for (collection, site, stain), pool in groups:
        draw = pool.iloc[rng.choice(len(pool), min(len(pool), args.candidates*args.per_group), replace=False)]
        usable = []
        for _, row in draw.iterrows():
            levels = by_series.get(row.SeriesInstanceUID)
            if levels is None:
                continue
            fine = nearest(levels, *FINE_UM, max_bytes=args.max_fine_mb*1e6)
            overview = nearest(levels, *OVERVIEW_UM, max_bytes=args.max_overview_mb*1e6)
            name = str(row.ContainerIdentifier).lower().replace(' ', '-').replace('/', '-')
            # GTEx keeps its original flat keys; other collections get a folder each.
            # One block can carry several slides (stains), so other keys add the series.
            key = name if collection == 'gtex' else f'{collection}/{name}-{row.crdc_series_uuid[:8]}'
            if fine is None or overview is None or key in taken:
                continue
            path = cache/(f'{row.ContainerIdentifier}-overview.dcm' if collection == 'gtex' else f'{row.crdc_series_uuid}-overview.dcm')
            usable.append((row, fine, overview, key, path))
        drawn.append(((collection, site, stain), len(pool), usable))
    every = [u for _, _, usable in drawn for u in usable]
    jobs = [(f'{BUCKET}/{u[0].crdc_series_uuid}/{u[2].crdc_instance_uuid}.dcm', u[4]) for u in every if not u[4].exists()]
    print(f'{len(every)} candidates, downloading {len(jobs)} overviews', flush=True)
    with ThreadPoolExecutor(24) as io:
        list(io.map(get, jobs))
    present = [str(u[4]) for u in every if u[4].exists()]
    with ProcessPoolExecutor(8) as workers:
        share_of = dict(zip(present, workers.map(tissue_share, present, chunksize=8)))
    for (collection, site, stain), size, usable in drawn:
        ranked = sorted(((share_of.get(str(u[4])), u) for u in usable if (share_of.get(str(u[4])) or 0) > .02),
                        key=lambda r: -r[0])
        for share, (row, fine, overview, key, path) in ranked[:args.per_group]:
            levels = {}
            for name, lv in (('fine', fine), ('overview', overview)):
                levels[name] = dict(url=f'{BUCKET}/{row.crdc_series_uuid}/{lv.crdc_instance_uuid}.dcm',
                                    bytes=int(lv.instance_size), um_per_px=float(lv.PixelSpacing_0)*1000,
                                    width=int(lv.TotalPixelMatrixColumns), height=int(lv.TotalPixelMatrixRows))
            levels['overview']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            pinned.append(dict(key=key, specimen=str(row.ContainerIdentifier), subject=row.PatientID, tissue=site,
                               snomed=row.primaryAnatomicStructure_code_designator_value_str,
                               collection=collection, stain=stain,
                               series_uid=row.SeriesInstanceUID, licence=row.license_short_name,
                               doi=row.source_DOI, objective=float(row.ObjectiveLensPower) if str(row.ObjectiveLensPower) not in ('nan', '<NA>', 'None') else 0.,
                               tissue_share=round(share, 4), levels=levels))
            taken.add(key)
        print(f'{collection:24s} {site[:24]:24s} {stain[:34]:34s} {min(len(ranked), args.per_group)}/{size}',
              flush=True)
    old['slides'] = pinned
    args.out.write_text(json.dumps(old, indent=2) + '\n')
    print(f'Pinned {len(pinned)} slides in {args.out.name}', flush=True)


if __name__ == '__main__':
    main()
