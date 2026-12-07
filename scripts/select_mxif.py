"""Choose multiplexed immunofluorescence slides (HTAN, NCI Imaging Data Commons) and pin
the channel instances that build_micrographs.py composites into colour images.

Each slide stores one DICOM instance per channel and pyramid level. For every fluorescence
series of the chosen collections this reads the header of each instance at the level nearest
--um (a ranged request), names its channel from the optical path, and picks up to six
markers by role: DNA, epithelium, stroma, immune cells, vessels, proliferation. Only public
IDs, the coded site, channel names and image geometry are recorded.

  python scripts/select_mxif.py            # writes data/mxif-sources.json
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import re
import time
import urllib.request
from pathlib import Path

import pydicom

ROOT = Path(__file__).resolve().parents[1]
BUCKET = 'https://idc-open-data.s3.amazonaws.com'
# Role, channel-name pattern, display colour (RGB, 0-1). The first matching channel wins.
ROLES = (
    ('DNA', r'hoechst|dapi|\bdna\b', (0., .35, 1.)),
    ('epithelium', r'keratin|pan.?ck|e.?cadherin|ecad|\bkrt|epcam', (0., 1., .2)),
    ('stroma', r'\bsma\b|smooth muscle|actin|desmin|vimentin|collagen', (1., .1, .1)),
    ('immune cells', r'\bcd45\b(?!ro)|ptprc|cd45$|\bcd68\b|\bcd3\b', (1., .8, 0.)),
    ('vessels', r'\bcd31\b|pecam|\bcd34\b', (1., 0., 1.)),
    ('proliferation', r'ki.?67|pcna', (0., 1., 1.)),
)
EXCLUDED_SITES = {'testis', 'epididymis', 'vagina', 'vulva', 'penis', 'scrotum'}


def header(url, size=65536):
    for _ in range(4):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes=0-{size}'})
            data = urllib.request.urlopen(req, timeout=60).read()
            return pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True, force=True)
        except Exception:
            size *= 4
            time.sleep(1)
    return None


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--collections', nargs='*', default=['htan_hms', 'htan_ohsu'])
    cli.add_argument('--um', type=float, nargs='*', default=[2.6, 1.0],
                     help='target pixel size (µm) per collection, in the same order')
    cli.add_argument('--out', type=Path, default=ROOT / 'data' / 'mxif-sources.json')
    args = cli.parse_args()
    from idc_index import IDCClient
    c = IDCClient()
    c.fetch_index('sm_index')
    c.fetch_index('sm_instance_index')
    slides = []
    for coll, um in zip(args.collections, args.um):
        series = c.sql_query(f"""
            select i.SeriesInstanceUID uid, i.crdc_series_uuid crdc, i.PatientID patient, i.source_DOI doi,
                   i.license_short_name licence, cast(s.primaryAnatomicStructure_CodeMeaning as varchar) site
            from index i join sm_index s using (SeriesInstanceUID)
            where i.collection_id = '{coll}' and cast(s.illuminationType_CodeMeaning as varchar) ilike '%fluor%'
            order by i.SeriesInstanceUID""")
        for _, s in series.iterrows():
            if str(s.site).lower() in EXCLUDED_SITES:
                continue
            inst = c.sql_query(f"""select PixelSpacing_0*1000 um, TotalPixelMatrixColumns w, TotalPixelMatrixRows h,
                                          instance_size bytes, crdc_instance_uuid u
                                   from sm_instance_index where SeriesInstanceUID = '{s.uid}'""")
            level = inst.um.iloc[(inst.um - um).abs().argsort().iloc[0]]
            rows = inst[(inst.um - level).abs() < 1e-6].sort_values('u')
            urls = [f'{BUCKET}/{s.crdc}/{u}.dcm' for u in rows.u]
            with ThreadPoolExecutor(12) as pool:
                heads = list(pool.map(header, urls))
            channels = []
            for (_, r), url, d in zip(rows.iterrows(), urls, heads):
                if d is None:
                    continue
                op = d.get('OpticalPathSequence', [])
                name = str(op[0].get('OpticalPathDescription') or op[0].get('OpticalPathIdentifier')) if op else ''
                ident = str(op[0].get('OpticalPathIdentifier', '')) if op else ''
                channels.append(dict(name=name, id=ident, url=url, bytes=int(r.bytes)))
            channels.sort(key=lambda ch: (int(ch['id']) if ch['id'].isdigit() else 10**6, ch['name']))
            picked, used = [], set()
            for role, pattern, colour in ROLES:
                for ch in channels:
                    if ch['url'] not in used and re.search(pattern, ch['name'], re.I):
                        picked.append(dict(role=role, colour=colour, **ch))
                        used.add(ch['url'])
                        break
            if len(picked) < 3 or picked[0]['role'] != 'DNA':
                print(f'{coll} {s.uid}: only {[p["role"] for p in picked]}, skipped')
                continue
            slides.append(dict(collection=coll, series=s.uid, patient=s.patient, site=s.site, doi=s.doi,
                               licence=s.licence, um=float(level), width=int(rows.w.iloc[0]),
                               height=int(rows.h.iloc[0]), channels=picked))
            print(f"{coll} {s.site}: {', '.join(p['name'] for p in picked)}", flush=True)
    args.out.write_text(json.dumps(dict(slides=slides), indent=1) + '\n')
    print(f'{len(slides)} slides written to {args.out}')


if __name__ == '__main__':
    main()
