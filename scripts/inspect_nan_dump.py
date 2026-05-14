import sys
import json
import torch
from pathlib import Path

p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('logs')
if p.is_dir():
    dumps = sorted(p.glob('nan_tensors_*.pt'))
    if not dumps:
        print('No matching .pt files in', p)
        sys.exit(2)
    path = dumps[-1]
else:
    path = p

print('Inspecting', path)
try:
    data = torch.load(str(path), map_location='cpu')
except Exception as e:
    print('Failed to load:', e)
    sys.exit(3)

out = {}
for k, v in data.items():
    info = {}
    if not isinstance(v, torch.Tensor):
        out[k] = {'type': type(v).__name__}
        continue
    t = v.detach().cpu()
    info['dtype'] = str(t.dtype)
    info['shape'] = list(t.shape)
    try:
        info['nan'] = bool(torch.isnan(t).any().item())
        info['inf'] = bool(torch.isinf(t).any().item())
    except Exception:
        info['nan'] = None
        info['inf'] = None
    try:
        info['min'] = float(t.min().item())
        info['max'] = float(t.max().item())
        info['mean'] = float(t.mean().item())
        info['abs_max'] = float(t.abs().max().item())
    except Exception:
        info['min'] = info['max'] = info['mean'] = info['abs_max'] = None
    out[k] = info

print(json.dumps(out, indent=2))
