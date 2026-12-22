"""Cache the frozen full-frame RGB prediction and validation decoder boundary."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from touchprompt.bridge import cache_rgb, metric_inputs
from touchprompt.upstream import build


def arr(x):
    return x.detach().cpu().numpy()


def cpu(x):
    if torch.is_tensor(x):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(cpu(v) for v in x)
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True, help='output manifest from build_pairs.py')
    p.add_argument('--sam-assets', type=Path, required=True)
    args = p.parse_args(); base = args.manifest.resolve().parent
    if base.is_relative_to(Path(__file__).resolve().parents[3]):
        p.error('use a generated manifest outside this checkout')
    rows = json.loads(args.manifest.read_text()); torch.set_num_threads(1); cv2.setNumThreads(1)
    os.environ['MOMENTUM_ENABLED'] = '0'
    est = build(args.sam_assets, 'cuda'); k = np.float32([[635,0,256],[0,635,256],[0,0,1]])
    memo = {}; required = set()
    for r in rows:
        if r['split'] == 'validation':
            with np.load(base / r['data']) as z:
                required.add(hashlib.sha256(np.ascontiguousarray(z['rgb']).tobytes()).hexdigest())
    for r in rows:
        out = (base / r['rgb']).resolve()
        if out.parent != base or out.exists():
            raise ValueError('refusing to overwrite or write outside the fresh cache directory')
        with np.load(base / r['data']) as z:
            pic = z['rgb']; assert np.array_equal(est.faces, z['F'])
        key = hashlib.sha256(np.ascontiguousarray(pic).tobytes()).hexdigest()
        if key not in memo:
            with torch.no_grad():
                cache = cache_rgb(est, pic, k); o = cache['output']; t = o['pred_cam_t']
                q, _ = metric_inputs(est.model, cache, 'P2-Hybrid')
                memo[key] = dict(v=arr(o['pred_vertices']+t[:,None])[0], kp=arr(o['pred_keypoints_3d']+t[:,None])[0],
                                 p=arr(o['mhr_model_params'])[0], s=arr(o['shape'])[0], t0=arr(t)[0], q=arr(q)[0],
                                 affine=arr(cache['batch']['affine_trans'].reshape(-1,2,3)[0]), rgb_hash=np.array(key))
                if key in required:
                    path = base / ('boundary_'+key+'.pt')
                    with path.open('xb') as stream:
                        torch.save(cpu(cache), stream)
                del cache, o
        with out.open('xb') as stream:
            np.savez(stream, **memo[key])
    print(f'{len(rows)} groups, {len(memo)} distinct RGB queries, {len(required)} validation boundaries')


if __name__ == '__main__':
    main()
