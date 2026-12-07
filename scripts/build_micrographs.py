"""Download, verify and convert the micrograph datasets (bacteria, fungi, cultured cells,
blood cells, antibody-stained tissue and cells, electron microscopy) into display-ready
images, and list them in data/micrographs.json.

JPEG sources (blood cells, Human Protein Atlas) are kept byte for byte as fine.jpg.

Each dataset gets one fixed display mapping, applied identically to every image in it:
8-bit colour images are kept as they are; 16-bit images get one intensity window for the
whole dataset; fluorescence channels are shown in their dye's conventional colour. The one
exception is multiplexed immunofluorescence (CyCIF), whose channel brightness differs by
orders of magnitude between slides: each channel gets one linear window per slide. No image
is thresholded, masked or sharpened."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
import sys
import urllib.error
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'assets' / 'micro' / 'raw'
OUT = ROOT / 'assets' / 'micro'
LIST = ROOT / 'data' / 'micrographs.json'
CPG = 'https://cellpainting-gallery.s3.amazonaws.com'

RED, GREEN, BLUE, ORANGE = (1., .25, .12), (.25, 1., .3), (.25, .45, 1.), (1., .55, .1)

DEEPBACS = [
    dict(id='deepbacs-saureus', record=5550933, organism='Staphylococcus aureus', group='Bacteria',
         sets=[('brightfield_dataset/*/full_images/brightfield/*', 'DIC', None, .080),
               ('brightfield_dataset/test/brightfield/*', 'DIC', None, .080),
               ('fluorescence_dataset/*/full_images/fluorescence/*', 'Fluorescence, Nile red membrane stain', RED, .080),
               ('fluorescence_dataset/test/fluorescence/*', 'Fluorescence, Nile red membrane stain', RED, .080)]),
    dict(id='deepbacs-bsubtilis', record=5550968, organism='Bacillus subtilis', group='Bacteria',
         sets=[('SplineDist_dataset/*/fluorescence/*', 'Fluorescence, FtsZ-GFP', GREEN, .065)]),
    dict(id='deepbacs-ecoli-growth', record=5551016, organism='Escherichia coli', group='Bacteria',
         sets=[('large_images/*/*', 'Brightfield', None, .079)]),
    dict(id='deepbacs-ecoli-stationary', record=6400327, organism='Escherichia coli', group='Bacteria',
         sets=[('*/brightfield/*', 'Brightfield', None, .158)]),
]
DEFUNGI = dict(url='https://archive.ics.uci.edu/static/public/773/defungi.zip', doi='10.24432/C5PS3P',
               classes={'H1': 'Candida albicans', 'H2': 'Aspergillus niger', 'H3': 'Trichophyton rubrum',
                        'H5': 'Trichophyton mentagrophytes', 'H6': 'Epidermophyton floccosum'})
# JUMP Cell Painting, U2OS cells, 20x, 0.598 µm per pixel. DNA (Hoechst) blue, ER
# (concanavalin A) green, actin, Golgi and membrane (phalloidin, WGA) red.
JUMP = dict(plate='cpg0016-jump/source_4/images/2021_04_26_Batch1/images/'
                  'BR00117035__2021-05-02T16_02_51-Measurement1/Images',
            channels=(('ch5', BLUE), ('ch4', GREEN), ('ch2', RED)), um=.598)


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def curl(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        partial = path.with_name(path.name + '.part')
        subprocess.run(['curl', '-fsSL', '--retry', '6', '--retry-all-errors', '-o', str(partial), url], check=True)
        partial.replace(path)
    return path


IMAGE_TYPES = {'.tif', '.tiff', '.png', '.jpg', '.jpeg'}


def read(path):
    ok, pages = cv2.imreadmulti(str(path), flags=cv2.IMREAD_UNCHANGED)
    img = pages[0] if ok and pages else cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f'unreadable image {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def window(images):
    """One intensity window for a whole dataset: its 0.5th to 99.8th percentile."""
    values = np.concatenate([(i[::4, ::4] if i.ndim >= 2 else i[::16]).ravel() for i in images]).astype(np.float32)
    return np.percentile(values, (.5, 99.8))


def to_display(img, lo_hi, colour):
    if img.ndim == 3 and img.dtype == np.uint8:
        return img
    lo, hi = lo_hi
    v = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    if colour is None:
        return np.rint(np.repeat(v[..., None], 3, axis=2)*255).astype(np.uint8)
    return np.rint(v[..., None]*np.array(colour, np.float32)*255).astype(np.uint8)


def write(entries, key, rgb, **meta):
    taken = {e['specimen'] for e in entries}
    base, n = key, 2
    while key in taken:
        key, n = f'{base}-{n}', n + 1
    folder = OUT / key
    folder.mkdir(parents=True, exist_ok=True)
    png = folder / 'fine.png'
    cv2.imwrite(str(png), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    fine = dict(um_per_px=meta.pop('um'), width=rgb.shape[1], height=rgb.shape[0], sha256=sha256(png))
    entries.append(dict(key=f'micro/{key}', specimen=key, kind='image', levels=dict(fine=fine), **meta))


def deepbacs(entries):
    for ds in DEEPBACS:
        record = json.loads(subprocess.check_output(['curl', '-fsSL', f"https://zenodo.org/api/records/{ds['record']}"]))
        item = next(f for f in record['files'] if f['key'].startswith('DeepBacs_Data'))
        archive = curl(item['links']['self'], RAW / f"z{ds['record']}" / 'data.zip')
        assert 'md5:' + hashlib.md5(archive.read_bytes()).hexdigest() == item['checksum'], archive
        folder = archive.parent / 'x'
        if not folder.exists():
            zipfile.ZipFile(archive).extractall(folder)
        for pattern, modality, colour, um in ds['sets']:
            files = sorted({p.resolve() for p in folder.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_TYPES})
            images = [read(p) for p in files]
            lo_hi = window(images) if images and images[0].dtype != np.uint8 else (0, 255)
            for path, img in zip(files, images):
                rgb = to_display(img, lo_hi, colour)
                name = f"{ds['id']}-{'fl' if colour else 'bf'}-{path.stem}".lower().replace('_', '-')
                write(entries, name, rgb, um=um, tissue=ds['organism'], group=ds['group'], modality=modality,
                      background=[0, 0, 0] if colour else [int(v) for v in np.median(rgb.reshape(-1, 3), 0)],
                      licence='CC BY 4.0', source=f"DeepBacs, Zenodo {ds['record']}",
                      doi=record.get('doi', ''), scale_known=True)


def defungi(entries, limit):
    archive = curl(DEFUNGI['url'], RAW / 'defungi' / 'data.zip')
    folder = archive.parent / 'x'
    if not folder.exists():
        zipfile.ZipFile(archive).extractall(folder)
    rng = np.random.default_rng(1513)
    for code, organism in DEFUNGI['classes'].items():
        files = sorted(p for p in (folder / code).glob('*') if p.suffix.lower() in IMAGE_TYPES)
        if limit:
            files = [files[i] for i in sorted(rng.choice(len(files), min(limit, len(files)), replace=False))]
        for path in files:
            rgb = read(path)
            if rgb.ndim != 3:
                continue
            write(entries, f'defungi-{code.lower()}-{path.stem}'.lower(), rgb[..., :3].astype(np.uint8),
                  um=.2, tissue=organism, group='Fungi', modality='Brightfield, direct examination',
                  background=[int(v) for v in np.percentile(rgb.reshape(-1, 3), 90, axis=0)],
                  licence='CC BY 4.0', source='DeFungi, UCI Machine Learning Repository', doi=DEFUNGI['doi'],
                  scale_known=False)


def jump(entries, sites):
    rng = np.random.default_rng(1513)
    wells = [(r, c) for r in range(1, 17) for c in range(1, 25)]
    picks = sorted({(wells[i], int(rng.integers(1, 10))) for i in rng.choice(len(wells), sites, replace=False)})
    stacks = []
    for (r, c), f in picks:
        planes = []
        for ch, _ in JUMP['channels']:
            name = f'r{r:02d}c{c:02d}f{f:02d}p01-{ch}sk1fk1fl1.tiff'
            planes.append(read(curl(f"{CPG}/{JUMP['plate']}/{name}", RAW / 'jump' / name)))
        stacks.append(((r, c, f), planes))
    windows = [window([s[1][k] for s in stacks]) for k in range(len(JUMP['channels']))]
    for (r, c, f), planes in stacks:
        rgb = np.zeros((*planes[0].shape, 3), np.float32)
        for img, (lo, hi), (_, colour) in zip(planes, windows, JUMP['channels']):
            v = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
            rgb += v[..., None]*np.array(colour, np.float32)
        write(entries, f'jump-br00117035-r{r:02d}c{c:02d}f{f:02d}', np.rint(np.clip(rgb, 0, 1)*255).astype(np.uint8),
              um=JUMP['um'], tissue='U2OS cells', group='Cultured cells',
              modality='Fluorescence, Cell Painting (DNA, ER, actin and membrane)', background=[0, 0, 0],
              licence='CC0 1.0', source='JUMP Cell Painting, Cell Painting Gallery cpg0016', doi='10.1038/s41592-024-02241-6',
              scale_known=True)


def fetch(url, tries=5, retry_forbidden=False):
    """Bytes at url, or None for a missing object (404, or 403 from a bucket that hides
    missing keys). Zarr chunks retry 403s too: under load S3 can refuse a chunk that
    exists, which once left HeLa slices partly blank."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or (e.code == 403 and (not retry_forbidden or k == tries - 1)):
                return None
            if k == tries - 1:
                raise
        except OSError:
            if k == tries - 1:
                raise
        time.sleep(.5 * 2**k)


def write_raw(entries, key, data, ext, **meta):
    """Keep an 8-bit source image exactly as published."""
    taken = {e['specimen'] for e in entries}
    base, n = key, 2
    while key in taken:
        key, n = f'{base}-{n}', n + 1
    folder = OUT / key
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'fine.{ext}'
    path.write_bytes(data)
    rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    fine = dict(um_per_px=meta.pop('um'), width=rgb.shape[1], height=rgb.shape[0], sha256=sha256(path))
    entries.append(dict(key=f'micro/{key}', specimen=key, kind='image', levels=dict(fine=fine), **meta))
    return rgb


# Peripheral blood cells, Acevedo et al. 2020 (Hospital Clinic of Barcelona, CellaVision
# DM96), CC BY 4.0. Pixel size is not published; about 0.1 µm is nominal.
BLOOD = dict(url='https://data.mendeley.com/public-files/datasets/snkd93bnjr/files/'
                 '2fc38728-2ae7-4a62-a857-032af82334c3/file_downloaded',
             sha256='6c50b82d1ab499b0b5a6beda0d0f75e6013df4a7233f116da354351ac10ca4f8',
             doi='10.17632/snkd93bnjr.1',
             classes={'basophil': 'Basophil', 'eosinophil': 'Eosinophil', 'erythroblast': 'Erythroblast',
                      'ig': 'Immature granulocyte', 'lymphocyte': 'Lymphocyte', 'monocyte': 'Monocyte',
                      'neutrophil': 'Neutrophil', 'platelet': 'Platelets'})


def blood(entries, per_class):
    archive = curl(BLOOD['url'], RAW / 'blood' / 'data.zip')
    assert sha256(archive) == BLOOD['sha256'], archive
    folder = archive.parent / 'x'
    if not folder.exists():
        zipfile.ZipFile(archive).extractall(folder)
    rng = np.random.default_rng(1513)
    for code, name in BLOOD['classes'].items():
        files = sorted(p for p in folder.rglob('*') if p.parent.name.lower() == code and p.suffix.lower() == '.jpg'
                       and not p.name.startswith('._') and '__MACOSX' not in p.parts)
        if per_class and len(files) > per_class:
            files = [files[i] for i in sorted(rng.choice(len(files), per_class, replace=False))]
        for path in files:
            data = path.read_bytes()
            rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if rgb is None:
                print(f'unreadable {path.name}', file=sys.stderr)
                continue
            edge = np.concatenate([rgb[:8].reshape(-1, 3), rgb[-8:].reshape(-1, 3)])[:, ::-1]
            write_raw(entries, f'blood-{code}-{path.stem}'.lower(), data, 'jpg', um=.1, tissue=name,
                      group='Blood cells', modality='Brightfield, peripheral blood smear',
                      background=[int(v) for v in np.median(edge, 0)], licence='CC BY 4.0',
                      source='Acevedo et al., Mendeley Data', doi=BLOOD['doi'], scale_known=False)


# Human Protein Atlas, CC BY 4.0: "Image credit: Human Protein Atlas", with a link to the
# image. Antibody-stained normal tissue (brown on blue) and immunofluorescent cell lines.
HPA = 'https://www.proteinatlas.org'
HPA_EXCLUDED = {'testis', 'epididymis', 'vagina', 'vulva', 'penis', 'scrotum'}


def hpa_gene(ensg):
    data = fetch(f'{HPA}/{ensg}.xml')
    return ET.fromstring(data) if data else None


def hpa(entries, genes, ihc_per_gene, if_per_gene):
    listing = json.loads(curl(f'{HPA}/api/search_download.php?search=&format=json&columns=g,eg&compress=no',
                              RAW / 'hpa' / 'genes.json').read_text())
    rng = np.random.default_rng(1513)
    picks = sorted(listing[i]['Ensembl'] for i in rng.choice(len(listing), genes, replace=False))
    with ThreadPoolExecutor(6) as io:
        trees = list(io.map(hpa_gene, picks))
    jobs = []
    for ensg, root in zip(picks, trees):
        if root is None:
            continue
        version = (root.get('{http://www.w3.org/2001/XMLSchema-instance}schemaLocation') or '').split('//')[-1].split('.')[0]
        gene = root.findtext('entry/name') or ensg
        page = f'https://{version}.proteinatlas.org/{ensg}' if version.startswith('v') else f'{HPA}/{ensg}'
        tissues = {}
        for te in root.iter('tissueExpression'):
            if te.get('assayType') != 'tissue':
                continue
            for sample in te.iter('sample'):
                organ = [sn.get('tissueDescription') for sn in sample.iter('snomed')][-1:]
                url = sample.findtext('assayImage/image/imageUrl')
                if url and organ and organ[0].lower() not in HPA_EXCLUDED and organ[0] not in tissues:
                    tissues[organ[0]] = url
        names = sorted(tissues)
        chosen = [names[i] for i in sorted(rng.choice(len(names), min(ihc_per_gene, len(names)), replace=False))]
        for organ in chosen:
            jobs.append(('ihc', ensg, gene, organ, tissues[organ], page + '/tissue', None))
        cells = []
        for ce in root.iter('cellExpression'):
            for d in ce.iter('data'):
                line = d.findtext('cellLine')
                for img in d.iter('image'):
                    url = img.findtext('imageUrl') or ''
                    if url.endswith('_blue_red_green.jpg'):
                        um = float((img.get('scale') or '0.08').replace('µm/px', ''))
                        cells.append((line, url, um, d.findtext('location')))
        for i in sorted(rng.choice(len(cells), min(if_per_gene, len(cells)), replace=False)) if cells else []:
            line, url, um, where = cells[i]
            jobs.append(('if', ensg, gene, line, url, page + '/subcellular', (um, where)))
    with ThreadPoolExecutor(6) as io:
        blobs = list(io.map(lambda j: fetch(j[4]), jobs))
    for (kind, ensg, gene, where, url, page, extra), data in zip(jobs, blobs):
        if not data:
            continue
        name = url.rsplit('/', 1)[-1].rsplit('.', 1)[0]
        if kind == 'ihc':
            rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            write_raw(entries, f'hpa-ihc-{gene}-{name}'.lower(), data, 'jpg', um=.5, tissue=where,
                      group='Human tissue, antibody stain',
                      modality=f'Immunohistochemistry: {gene} (brown), hematoxylin (blue)',
                      background=[int(v) for v in np.percentile(rgb.reshape(-1, 3)[:, ::-1], 90, axis=0)],
                      licence='CC BY 4.0', source='Human Protein Atlas', doi='', url=url, page=page,
                      scale_known=False)
        else:
            um, location = extra
            write_raw(entries, f'hpa-if-{gene}-{name}'.lower(), data, 'jpg', um=um, tissue=f'{where} cells',
                      group='Cultured cells',
                      modality=f'Immunofluorescence: nucleus (blue), microtubules (red), {gene} (green)',
                      background=[0, 0, 0], licence='CC BY 4.0', source='Human Protein Atlas', doi='',
                      url=url, page=page, location=location, scale_known=True)


def hpaif(entries, genes, per_gene):
    """More Human Protein Atlas immunofluorescence, as its four-colour composite (nucleus
    blue, microtubules red, ER yellow, the protein green), from a separate draw of genes."""
    listing = json.loads(curl(f'{HPA}/api/search_download.php?search=&format=json&columns=g,eg&compress=no',
                              RAW / 'hpa' / 'genes.json').read_text())
    rng = np.random.default_rng(2026)
    picks = sorted(listing[i]['Ensembl'] for i in rng.choice(len(listing), genes, replace=False))
    with ThreadPoolExecutor(6) as io:
        trees = list(io.map(hpa_gene, picks))
    have = {e.get('url') for e in entries}
    jobs = []
    for ensg, root in zip(picks, trees):
        if root is None:
            continue
        version = (root.get('{http://www.w3.org/2001/XMLSchema-instance}schemaLocation') or '').split('//')[-1].split('.')[0]
        gene = root.findtext('entry/name') or ensg
        page = f'https://{version}.proteinatlas.org/{ensg}' if version.startswith('v') else f'{HPA}/{ensg}'
        cells = []
        for ce in root.iter('cellExpression'):
            for d in ce.iter('data'):
                line = d.findtext('cellLine')
                for img in d.iter('image'):
                    url = img.findtext('imageUrl') or ''
                    if url.endswith('_blue_red_green.jpg'):
                        url = url.replace('_blue_red_green.jpg', '_blue_red_green_yellow.jpg')
                        if url not in have:
                            um = float((img.get('scale') or '0.08').replace('µm/px', ''))
                            cells.append((line, url, um, d.findtext('location')))
        for i in sorted(rng.choice(len(cells), min(per_gene, len(cells)), replace=False)) if cells else []:
            jobs.append((gene, page + '/subcellular', *cells[i]))
    with ThreadPoolExecutor(6) as io:
        blobs = list(io.map(lambda j: fetch(j[3]), jobs))
    for (gene, page, line, url, um, location), data in zip(jobs, blobs):
        if data:
            write_raw(entries, f'hpaif-{gene}-{url.rsplit("/", 1)[-1].rsplit(".", 1)[0]}'.lower(), data, 'jpg', um=um,
                      tissue=f'{line} cells', group='Cultured cells',
                      modality=f'Immunofluorescence: nucleus (blue), microtubules (red), ER (yellow), {gene} (green)',
                      background=[0, 0, 0], licence='CC BY 4.0', source='Human Protein Atlas', doi='',
                      url=url, page=page, location=location, scale_known=True)


# Multiplexed immunofluorescence (CyCIF) of whole tissue sections, HTAN (Harvard Medical
# School), from the NCI Imaging Data Commons, CC BY 4.0. data/mxif-sources.json pins the
# channel instances (scripts/select_mxif.py): up to six markers, each in a fixed colour,
# added. Each channel's window runs from the 30th to the 99.7th percentile of its values
# on the tissue, one linear window per image and channel; nothing else is adjusted. (Only
# exact float operations, so every machine builds the same pixels.)
MXIF_LIST = ROOT / 'data' / 'mxif-sources.json'


def dicom_plane(data):
    import io
    import pydicom
    d = pydicom.dcmread(io.BytesIO(data))
    W, H, R, C = int(d.TotalPixelMatrixColumns), int(d.TotalPixelMatrixRows), int(d.Rows), int(d.Columns)
    frames = d.pixel_array.reshape(-1, R, C)
    nx = -(-W // C)
    out = np.zeros((-(-H // R)*R, nx*C), frames.dtype)
    for i, f in enumerate(frames):
        y, x = divmod(i, nx)
        out[y*R:(y+1)*R, x*C:(x+1)*C] = f
    return out[:H, :W]


def mxif(entries, collections=('htan_hms',)):
    """Multiplexed immunofluorescence (CyCIF) whole slides from HTAN HMS, as colour composites
    of up to six markers (data/mxif-sources.json). Each channel's linear window runs from the
    30th to the 99.7th percentile of that channel within tissue (DNA above its 60th
    percentile), the same for every pixel of the slide."""
    slides = [s for s in json.loads(MXIF_LIST.read_text())['slides'] if s['collection'] in collections]
    for n, s in enumerate(slides):
        with ThreadPoolExecutor(6) as io:
            planes = list(io.map(lambda ch: dicom_plane(fetch(ch['url'], tries=8)), s['channels']))
        dna = planes[0][::8, ::8].astype(np.float32)
        on = dna > np.percentile(dna, 60)
        rgb = np.zeros((*planes[0].shape, 3), np.float32)
        for plane, ch in zip(planes, s['channels']):
            sub = plane[::8, ::8][on].astype(np.float32)
            lo, hi = np.percentile(sub, 30), np.percentile(sub, 99.7)
            v = np.clip((plane.astype(np.float32) - np.float32(lo)) / np.float32(max(hi - lo, 1.)), 0, 1)
            rgb += v[..., None] * np.array(ch['colour'], np.float32) * (1. if ch['role'] == 'DNA' else .7)
        # Keep the tissue's bounding box (DNA above its window floor), with a 0.25 mm margin.
        ys, xs = np.nonzero(on)
        m = int(round(250 / s['um'] / 8))
        y0, y1 = max(0, (ys.min() - m)*8), min(rgb.shape[0], (ys.max() + m + 1)*8)
        x0, x1 = max(0, (xs.min() - m)*8), min(rgb.shape[1], (xs.max() + m + 1)*8)
        rgb = np.rint(np.clip(rgb[y0:y1, x0:x1], 0, 1)*255).astype(np.uint8)
        names = ', '.join(f"{ch['name']} ({colour_name(ch['colour'])})" for ch in s['channels'])
        write(entries, f"mxif-{s['collection'].replace('_', '')}-{s['series'].split('.')[-3]}", rgb, um=s['um'],
              tissue=s['site'], group='Human tissue, multiplexed immunofluorescence',
              modality=f'Multiplexed immunofluorescence (CyCIF): {names}', background=[0, 0, 0],
              licence=s['licence'], source=f"HTAN {s['collection'].split('_')[1].upper()}, NCI Imaging Data Commons",
              doi=s['doi'], series=s['series'], scale_known=True)
        print(f'mxif {n+1}/{len(slides)} {s["site"]} {rgb.shape}', file=sys.stderr, flush=True)


def colour_name(c):
    return {(0., .35, 1.): 'blue', (0., 1., .2): 'green', (1., .1, .1): 'red', (1., .8, 0.): 'yellow',
            (1., 0., 1.): 'magenta', (0., 1., 1.): 'cyan'}.get(tuple(c), 'grey')


# OpenOrganelle (Janelia COSEM), focused ion beam SEM volumes, CC BY 4.0. Planes are cut
# across the volume's two longest axes at a level at most 1,700 pixels wide, unadjusted.
COSEM = 'https://janelia-cosem-datasets.s3.amazonaws.com'
EM_SETS = {
    'jrc_hela-2': ('HeLa cell', 'Human', 'Cultured cells'), 'jrc_jurkat-1': ('Jurkat T cell', 'Human', 'Cultured cells'),
    'jrc_macrophage-2': ('Macrophage', 'Mouse', 'Cultured cells'), 'jrc_cos7-11': ('COS-7 cell', 'Monkey', 'Cultured cells'),
    'jrc_ctl-id8-1': ('Cytotoxic T cell and ID8 cell', 'Mouse', 'Cultured cells'),
    'jrc_sum159-1': ('SUM159 breast cancer cell', 'Human', 'Cultured cells'),
    'jrc_ccl81-covid-1': ('Vero cell, SARS-CoV-2 infected', 'Monkey', 'Cultured cells'),
    'jrc_mus-liver': ('Liver', 'Mouse', 'Animal tissue'), 'jrc_mus-kidney': ('Kidney', 'Mouse', 'Animal tissue'),
    'jrc_mus-heart-1': ('Heart', 'Mouse', 'Animal tissue'), 'jrc_mus-pancreas-1': ('Pancreas', 'Mouse', 'Animal tissue'),
    'jrc_mus-lung-2a': ('Lung', 'Mouse', 'Animal tissue'), 'jrc_mus-thymus-1': ('Thymus', 'Mouse', 'Animal tissue'),
    'jrc_mus-skin-1': ('Skin', 'Mouse', 'Animal tissue'), 'jrc_mus-skel-muscle-1': ('Skeletal muscle', 'Mouse', 'Animal tissue'),
    'jrc_mus-salivary-1': ('Salivary gland', 'Mouse', 'Animal tissue'),
    'jrc_mus-duodenum-1a': ('Duodenum', 'Mouse', 'Animal tissue'),
    'jrc_mus-choroid-plexus-3': ('Choroid plexus', 'Mouse', 'Animal tissue'),
    'jrc_mus-cerebellum-4': ('Cerebellum', 'Mouse', 'Animal tissue'), 'jrc_mus-cortex-2': ('Cerebral cortex', 'Mouse', 'Animal tissue'),
    'jrc_mus-hippocampus-1': ('Hippocampus', 'Mouse', 'Animal tissue'),
    'jrc_mus-meissner-corpuscle-1': ('Meissner corpuscle', 'Mouse', 'Animal tissue'),
    'jrc_mus-pacinian-corpuscle': ('Pacinian corpuscle', 'Mouse', 'Animal tissue'),
    'jrc_mus-guard-hair-follicle': ('Hair follicle', 'Mouse', 'Animal tissue'),
    'jrc_hum-airway-14953vc': ('Airway epithelium', 'Human', 'Human tissue, electron microscopy'),
    'jrc_zf-cardiac-1': ('Heart', 'Zebrafish', 'Animal tissue'),
    'jrc_dauer-larva': ('Dauer larva', 'C. elegans', 'Animal tissue'),
    'jrc_fly-mb-1a': ('Mushroom body (brain)', 'Fruit fly', 'Animal tissue'),
    'jrc_fly-larva-1': ('Larva', 'Fruit fly', 'Animal tissue'),
}


def zarr_plane(base, level, axis, index, shape, chunks, codec, sep):
    other = [a for a in range(3) if a != axis]
    out = np.zeros([shape[a] for a in other], np.uint8)
    ca, off = index // chunks[axis], index % chunks[axis]
    tiles = [(i, j) for i in range(-(-shape[other[0]] // chunks[other[0]]))
             for j in range(-(-shape[other[1]] // chunks[other[1]]))]

    def tile(ij):
        coords = [0, 0, 0]
        coords[axis], coords[other[0]], coords[other[1]] = ca, ij[0], ij[1]
        return fetch(f'{base}/s{level}/' + sep.join(map(str, coords)), tries=8, retry_forbidden=True)
    with ThreadPoolExecutor(24) as io:
        blobs = list(io.map(tile, tiles))
    for (i, j), blob in zip(tiles, blobs):
        if blob is None:
            continue
        block = np.frombuffer(codec.decode(blob), np.uint8).reshape(chunks)
        plane = np.take(block, off, axis=axis)
        y0, x0 = i*chunks[other[0]], j*chunks[other[1]]
        h, w = min(plane.shape[0], out.shape[0]-y0), min(plane.shape[1], out.shape[1]-x0)
        out[y0:y0+h, x0:x0+w] = plane[:h, :w]
    return out


def em(entries, slices, width=1700):
    import numcodecs
    for ds, (what, organism, group) in EM_SETS.items():
        base = attrs = None
        for recon in ('recon-1', 'recon-2'):
            base = f'{COSEM}/{ds}/{ds}.zarr/{recon}/em/fibsem-uint8'
            attrs = fetch(base + '/.zattrs')
            if attrs:
                break
        if not attrs:
            print(f'{ds}: no 8-bit EM volume', file=sys.stderr)
            continue
        scales = [d['coordinateTransformations'][0]['scale'] for d in json.loads(attrs)['multiscales'][0]['datasets']]
        for level in range(len(scales)):
            meta = json.loads(fetch(f'{base}/s{level}/.zarray'))
            shape = meta['shape']
            physical = [n*s for n, s in zip(shape, scales[level])]
            axis = int(np.argmin(physical))
            if max(n for a, n in enumerate(shape) if a != axis) <= width:
                break
        codec = numcodecs.get_codec(meta['compressor'])
        sep = meta.get('dimension_separator', '.')
        other = [a for a in range(3) if a != axis]
        planes = []
        for k, index in enumerate(np.linspace(.15, .85, slices)*(shape[axis]-1)):
            plane = zarr_plane(base, level, axis, int(index), shape, meta['chunks'], codec, sep)
            # Square pixels at the coarser of the two spacings.
            sy, sx = scales[level][other[0]], scales[level][other[1]]
            pitch = max(sy, sx)
            plane = cv2.resize(plane, (max(1, round(plane.shape[1]*sx/pitch)), max(1, round(plane.shape[0]*sy/pitch))),
                               interpolation=cv2.INTER_AREA)
            if (plane > 0).mean() >= .5:
                planes.append((k, plane))
        if not planes:
            continue
        # One linear intensity window for the whole dataset, as for the 16-bit sets.
        lo, hi = window([pl[pl > 0] for _, pl in planes])
        for k, plane in planes:
            v = np.clip((plane.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
            grey = np.rint(v*255).astype(np.uint8)
            write(entries, f'em-{ds}-{k}'.replace('_', '-'), np.repeat(grey[..., None], 3, axis=2), um=pitch/1000,
                  tissue=what, organism=organism, group=group, modality='Electron microscopy, FIB-SEM',
                  background=[int(np.median(grey))]*3, licence='CC BY 4.0',
                  source=f'OpenOrganelle, Janelia COSEM ({ds})', doi='10.1038/s41586-021-03977-3',
                  scale_known=True)
        print(f'{ds}: level s{level}, {shape}', file=sys.stderr, flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--fungi-per-class', type=int, default=0, help='0 keeps every DeFungi image')
    cli.add_argument('--jump-sites', type=int, default=300)
    cli.add_argument('--blood-per-class', type=int, default=500)
    cli.add_argument('--hpa-genes', type=int, default=400)
    cli.add_argument('--hpa-ihc-per-gene', type=int, default=5)
    cli.add_argument('--hpa-if-per-gene', type=int, default=2)
    cli.add_argument('--em-slices', type=int, default=8)
    cli.add_argument('--hpaif-genes', type=int, default=350)
    cli.add_argument('--hpaif-per-gene', type=int, default=4)
    cli.add_argument('--sets', nargs='*', default=['deepbacs', 'defungi', 'jump', 'blood', 'hpa', 'em', 'hpaif', 'mxif'])
    cli.add_argument('--update', action='store_true',
                     help='rebuild only --sets and keep every other entry of the existing list')
    args = cli.parse_args()
    entries = []
    if args.update:
        entries = [e for e in json.loads(LIST.read_text())['images'] if e['specimen'].split('-')[0] not in args.sets]
    if 'deepbacs' in args.sets:
        deepbacs(entries)
    if 'defungi' in args.sets:
        defungi(entries, args.fungi_per_class)
    if 'jump' in args.sets:
        jump(entries, args.jump_sites)
    if 'blood' in args.sets:
        blood(entries, args.blood_per_class)
    if 'hpa' in args.sets:
        hpa(entries, args.hpa_genes, args.hpa_ihc_per_gene, args.hpa_if_per_gene)
    if 'em' in args.sets:
        em(entries, args.em_slices)
    if 'hpaif' in args.sets:
        hpaif(entries, args.hpaif_genes, args.hpaif_per_gene)
    if 'mxif' in args.sets:
        mxif(entries)
    LIST.write_text(json.dumps(dict(images=entries), indent=1) + '\n')
    counts = {}
    for e in entries:
        counts[e['group']] = counts.get(e['group'], 0) + 1
    print(f'{len(entries)} micrographs: {counts}', file=sys.stderr)


if __name__ == '__main__':
    main()
