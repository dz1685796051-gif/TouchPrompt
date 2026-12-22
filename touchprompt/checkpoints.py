"""Load externally supplied, digest-pinned adapters; no weights are distributed here."""
import os
from pathlib import Path
from hashlib import sha256
import torch
from .model import TouchAdapter, MetricAdapter

ROOT = Path(__file__).resolve().parents[1]
HASHES = {
    'P2-Hybrid-Metric': '84da2b0e0ce865897011f7f947a6f058f7121b5f9f5e09831f9f87c5a659b202',
    'P1-Metric': '668b19482c3cc989365409f86f7c467200acb95c1e7eeb82b4d1dbbb9e3acef7',
    'P2-Hybrid': '10ac6fa431b81803764a89e3a590d961f2ac1ee24a6792c85cb70dd57775e54a',
}
P1_SHA = 'c157e396320c825e8e9b621f685b0df8e54d318cfbcd84f7e0faf7c424ad1c79'


def payload(path, digest):
    import io
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError('Checkpoint SHA256 mismatch')
    return torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)


def load_adapter(name, p1_base=None, device='cpu'):
    location = os.environ.get('TOUCHPROMPT_WEIGHTS')
    if not location:
        raise FileNotFoundError('Source-only release. Set TOUCHPROMPT_WEIGHTS to an authorized external checkpoint directory.')
    directory = Path(location).expanduser().resolve()
    if directory.is_relative_to(ROOT):
        raise ValueError('Store checkpoints outside this repository')
    ck = payload(directory / (name + '_best.pt'), HASHES[name])
    kind = name.removesuffix('-Metric')
    if name == kind:
        base_ck = ck
    else:
        expected = P1_SHA if kind == 'P1' else HASHES[kind]
        if ck['base_kind'] != kind or ck['base_weight_sha256'] != expected:
            raise ValueError('Unrecognized base checkpoint lineage')
        if kind == 'P1' and p1_base is None:
            raise ValueError('P1-Metric needs a separately supplied P1 adapter (--p1-base); no random fallback')
        base_ck = payload(p1_base if kind == 'P1' else directory / (kind + '_best.pt'), expected)
    if base_ck['kind'] != kind:
        raise ValueError('Adapter kind mismatch')
    base = TouchAdapter(kind, hidden=base_ck['hidden'])
    base.load_state_dict(base_ck['state_dict'], strict=True)
    if name != kind:
        model = MetricAdapter(base)
        state = model.state_dict()
        head = ck['state_dict']
        if set(head) != {k for k in state if not k.startswith('base.')}:
            raise ValueError('Incomplete metric head')
        model.load_state_dict({**state, **head}, strict=True)
    else:
        model = base
    return model.to(device).eval()
