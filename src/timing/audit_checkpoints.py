"""Read-only metadata audit of CLDRoute release and localized Congestion checkpoints."""
import json
from pathlib import Path

import torch

from src.timing.runtime import sha256

out = {}
for node, variant in [('n14', 'control'), ('n14', 'unified'), ('n28', 'control')]:
    name = f'ldm_Cong_{variant}_best_gen.pt'
    paths = [Path(f'ckpts/checkpoints/{node}/{name}'),
             Path(f'reproduction/test_eval/checkpoints/{node}_cong_{variant}/{name}')]
    states = []
    for p in paths:
        c = torch.load(p, map_location='cpu', weights_only=True, mmap=True)
        cfg = p.with_name('latent_config.json')
        entry = {'size': p.stat().st_size, 'sha256': sha256(p), 'keys': list(c),
                 'metadata': {k: c.get(k) for k in ('task', 'tech', 'C_feat', 'base_channels', 'latent_ch',
                   'H_latent', 'W_latent', 'drop_feat_ch', 'proj_type', 'feat_proj_ch', 'vae_type', 'vae_dir',
                   'ae_ckpt', 'z_clip', 'cfg_drop_prob', 'pred_type', 'beta_schedule', 'diffusion_steps', 'epoch')},
                 'localized_config': json.loads(cfg.read_text()) if cfg.is_file() else None}
        ema = c.get('ema', {})
        shadow = ema.get('shadow', ema)
        entry['ema_keys'] = list(ema) if 'shadow' in ema else None
        entry['ema_tensor_count'] = len(shadow)
        entry['ema_prefix_counts'] = {pre: sum(k.startswith(pre) for k in shadow) for pre in ('cond.', 'net.', 'proj.')}
        for k in ('net', 'model', 'conditioner', 'feat_proj'):
            if k in c and isinstance(c[k], dict):
                entry[k] = {'tensor_count': len(c[k]), 'first': {n: list(v.shape) for n, v in list(c[k].items())[:4]}}
        spatial = 'conditioner' if 'conditioner' in c else 'feat_proj'
        prefix = 'cond.' if spatial == 'conditioner' else 'proj.'
        weights = c[spatial]
        averaged = {k[len(prefix):]: v for k, v in shadow.items() if k.startswith(prefix)}
        if spatial == 'conditioner':
            entry[spatial]['shapes'] = {n: list(weights[n].shape) for n in
                ('encoder.in_conv.weight', 'zero64.conv.weight', 'zero32.conv.weight', 'zero16.conv.weight')}
        if averaged:
            assert weights.keys() == averaged.keys()
            entry[spatial]['max_abs_diff_ema_vs_unaveraged'] = max(float((v - averaged[n]).abs().max()) for n, v in weights.items())
        states.append((weights, averaged))
        out[str(p)] = entry
    out[str(paths[-1])]['spatial_weights_equal_to_original'] = all(
        original.keys() == localized.keys() and all(torch.equal(original[key], localized[key]) for key in original)
        for original, localized in zip(*states)
    )
Path('reproduction/timing/phase2/checkpoint_audit.json').write_text(json.dumps(out, indent=2) + '\n')

