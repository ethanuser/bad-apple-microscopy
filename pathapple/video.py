"""Encode a saved run as video: one workstation frame per match, piped to FFmpeg with
the song's audio. Frames are drawn by forked workers in contiguous blocks, so each
worker mostly stays on one decoded slide."""
import json
import multiprocessing
import os
import subprocess
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import Pose
from .layouts import LAYOUTS, SIZES, atlas
from .media import VIDEO
from . import render
from .render import frame_info, magnification

BLOCK = 12
BLOCK_TIMEOUT = 1800   # s; a worker that dies (e.g. macOS fork safety) would otherwise hang the pool
_JOB = {}


def frames_for(record, slides, originals, style):
    rows = record['frames']
    scores = [r['silhouette']['metrics']['score'] for r in rows]
    history = [(Pose(**r['silhouette']['pose']), magnification(Pose(**r['silhouette']['pose']))) for r in rows]
    total = record['source_frame_count']
    for t, r in enumerate(rows):
        yield t, dict(match=r['silhouette'], original=originals[t], frame_no=r['source_frame']+1, total=total,
                      time_s=r['time_s'], scores=scores, t=t, style=style, history=history[max(0, t-300):t])


def draw(t):
    j = _JOB
    args = j['frames'][t]
    F = frame_info(j['slides'], args['match'], args['original'], args['frame_no'], args['total'], args['time_s'],
                   args['scores'], args['t'], args['style'], args['history'], args.get('tone'))
    return LAYOUTS[j['layout']](F).tobytes()


def _tone_block(bounds):
    """Raw tone of each frame in bounds; also fills the viewport cache for the drawing pass."""
    from . import tone
    from .styles import background
    j, out = _JOB, []
    for t in range(*bounds):
        args = j['frames'][t]
        F = frame_info(j['slides'], args['match'], args['original'], args['frame_no'], args['total'],
                       args['time_s'], args['scores'], args['t'], args['style'])
        field = render.viewport(F, (360, 270))
        grey = np.asarray(Image.fromarray(np.asarray(args['original'])).convert('L').resize((360, 270), Image.BILINEAR))
        out.append(tone.params(field, background(F['slide']), grey >= 128, F['pose'].invert))
    return out


def tone_pass(frames, n):
    """Per-frame tone, smoothed within each run of frames on one slide."""
    from . import tone
    bounds = [(lo, min(lo+BLOCK, len(frames))) for lo in range(0, len(frames), BLOCK)]
    if n > 1:
        with multiprocessing.get_context('fork').Pool(n) as pool:
            rows = [r for block in pool.map(_tone_block, bounds) for r in block]
    else:
        rows = [r for b in bounds for r in _tone_block(b)]
    shots = [frames[t]['match']['pose']['slide'] for t in range(len(frames))]
    return tone.smooth(rows, shots)


def _render_block(bounds):
    return [draw(t) for t in range(*bounds)]


def _prepare_cards(layout, sample_frames):
    """Run in a spawned process: draw one frame per tissue so every anatomy card the
    layout needs is rendered with OpenGL and cached on disk."""
    from .geometry import load_slides
    slides = load_slides()
    for args in sample_frames:
        F = frame_info(slides, args['match'], args['original'], args['frame_no'], args['total'], args['time_s'],
                       args['scores'], args['t'], args['style'], args['history'])
        LAYOUTS[layout](F)


def workers():
    n = os.cpu_count() or 1
    for name in ('SLURM_CPUS_PER_TASK', 'CPU_LIMIT'):
        if os.environ.get(name):
            n = max(1, int(float(os.environ[name])))
    return max(1, min(6, n))     # each worker holds up to two decoded slides


def card_key(slide):
    # Images with no place in the body get a specimen card; keep their keys apart from atlas
    # entries of the same name (a CyCIF "Sigmoid colon" against GTEx's sigmoid colon).
    return atlas(slide) or f'specimen: {slide.tissue}'


def encode(output, record, slides, originals, layout='workstation', style='natural', name=None):
    conf = record['config']
    SIZE = SIZES[layout]
    name = name or ('bad-apple-pathology.mp4' if layout == 'workstation' else f'bad-apple-pathology-{layout}.mp4')
    frames = dict(frames_for(record, slides, originals, style))
    # One sample frame per anatomy card: the card follows the atlas entry, not the tissue
    # name (a GTEx liver has its registered block, a TCGA liver an approximate site).
    card = lambda a: card_key(slides[a['match']['pose']['slide']])
    seen, samples = set(), []
    for t, args in frames.items():
        if card(args) not in seen:
            seen.add(card(args))
            samples.append(args)
    # Drawing a sample frame means decoding its slide; remember which cards are already
    # drawn so a rerun skips them.
    from .anatomy import HRA, scene_digest
    from .render import CARD_VERSION
    stamp = HRA/'cards'/f'prepared-{layout}.json'
    digest = f'{CARD_VERSION}:{scene_digest()}:atlas-keys-2'
    known = json.loads(stamp.read_text()) if stamp.exists() else {}
    ready = set(known.get('tissues', [])) if known.get('digest') == digest else set()
    todo = [a for a in samples if card(a) not in ready]
    if todo:
        with multiprocessing.get_context('spawn').Pool(1) as pool:
            pool.apply(_prepare_cards, (layout, todo))
        stamp.write_text(json.dumps(dict(digest=digest, tissues=sorted(ready | seen))))
    path = output/name
    if os.environ.get('PATHAPPLE_VIEWPORT_CACHE', '1') != '0':
        render.VIEWPORT_CACHE = output/'viewports'   # inherited by the forked frame workers
    with tempfile.NamedTemporaryFile(dir=output, suffix='.mp4', delete=False) as f:
        temp = Path(f.name)
    args = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{SIZE[0]}x{SIZE[1]}', '-r', str(conf['fps']), '-i', 'pipe:0',
            '-ss', str(conf['start']), '-i', str(VIDEO), '-map', '0:v:0', '-map', '1:a:0?',
            '-t', str(len(frames)/conf['fps']), '-c:v', 'libx264', '-preset', 'fast', '-crf', '16',
            '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart',
            '-metadata', 'title=Bad Apple!! / Closest Histology Slide',
            '-metadata', 'comment=Images: GTEx, TCGA, CPTAC and other collections via NCI Imaging Data Commons '
            '(CC BY 3.0 and 4.0); Human Protein Atlas; OpenOrganelle; DeepBacs; DeFungi; JUMP Cell Painting; '
            'Acevedo et al. blood cells (CC BY 4.0 or CC0). '
            'Anatomy: Human Reference Atlas 3D reference organs, CC BY 4.0. Shadow PV: Anira. '
            'Music: Alstroemeria Records, nomico, ZUN. See accompanying credits.', str(temp)]
    blocks = [(lo, min(lo+BLOCK, len(frames))) for lo in range(0, len(frames), BLOCK)]
    n = workers()
    _JOB.update(frames=frames, slides=slides, layout=layout)
    done = 0
    try:
        if os.environ.get('PATHAPPLE_TONE', '1') != '0':
            os.environ['PATHAPPLE_NO_GL'] = '1'
            print('Choosing each frame\'s tone', flush=True)
            tones = tone_pass(frames, n)
            for t, tone in enumerate(tones):
                frames[t]['tone'] = tone
            # Logged beside matches.json, so any frame's viewport can be redrawn exactly.
            (output/'tone.json').write_text(json.dumps(dict(
                note='Per-frame global tone (a, b, saturation): out = a*in + b, then saturation; see pathapple/tone.py',
                frames=[[round(x, 6) for x in tone] for tone in tones])) + '\n')
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            try:
                def write(chunk):
                    nonlocal done
                    for raw in chunk:
                        if done == 0:
                            Image.frombytes('RGB', SIZE, raw).save(output/f'preview-{layout}.jpg', quality=94)
                        proc.stdin.write(raw)
                        done += 1
                    if done % 240 < BLOCK or done == len(frames):
                        print(f'Rendered {done}/{len(frames)} frames', flush=True)
                if n > 1:
                    os.environ['PATHAPPLE_NO_GL'] = '1'   # inherited by the forked workers only
                    with multiprocessing.get_context('fork').Pool(n) as pool:
                        pending = deque()
                        for blk in blocks:
                            pending.append(pool.apply_async(_render_block, (blk,)))
                            if len(pending) >= 2*n:
                                write(pending.popleft().get(timeout=BLOCK_TIMEOUT))
                        while pending:
                            write(pending.popleft().get(timeout=BLOCK_TIMEOUT))
                else:
                    for blk in blocks:
                        write(_render_block(blk))
            finally:
                proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError('FFmpeg failed to encode video')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
        _JOB.clear()
        os.environ.pop('PATHAPPLE_NO_GL', None)
    print(f'Rendered {path}', flush=True)
    return path
