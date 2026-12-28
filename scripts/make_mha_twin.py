"""Build an MHA copy of a GQA Llama checkpoint by repeating its key/value heads.

The copy computes the same function but keeps a larger KV cache.

Usage: python scripts/make_mha_twin.py <source_dir> <output_dir>
"""

import json, os, shutil, sys
import torch
from safetensors.torch import load_file, save_file


def expand(w, kv_heads, n_rep, head_dim):
    return w.view(kv_heads, head_dim, -1).repeat_interleave(n_rep, dim=0).reshape(kv_heads * n_rep * head_dim, -1)


def main(src, dst):
    cfg = json.load(open(os.path.join(src, 'config.json')))
    heads, kv = cfg['num_attention_heads'], cfg['num_key_value_heads']
    head_dim = cfg['hidden_size'] // heads
    n_rep = heads // kv
    assert heads % kv == 0 and n_rep > 1, (heads, kv)
    sd = load_file(os.path.join(src, 'model.safetensors'))
    n = 0
    for k in list(sd):
        if k.endswith(('self_attn.k_proj.weight', 'self_attn.v_proj.weight')):
            assert sd[k].shape == (kv * head_dim, cfg['hidden_size']), (k, sd[k].shape)
            sd[k] = expand(sd[k], kv, n_rep, head_dim).contiguous()
            n += 1
    assert n == 2 * cfg['num_hidden_layers'], n
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if f not in ('model.safetensors', 'config.json') and os.path.isfile(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), dst)
    cfg['num_key_value_heads'] = heads
    json.dump(cfg, open(os.path.join(dst, 'config.json'), 'w'), indent=2)
    save_file(sd, os.path.join(dst, 'model.safetensors'), metadata={'format': 'pt'})
    print(f'{dst}: {n} projections expanded x{n_rep}, num_key_value_heads {kv} -> {heads}')


if __name__ == '__main__':
    w = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2 * 3, 4)
    e = expand(w, 2, 2, 3)
    assert torch.equal(e.view(4, 3, 4)[1], w.view(2, 3, 4)[0]) and torch.equal(e.view(4, 3, 4)[2], w.view(2, 3, 4)[1])
    main(sys.argv[1], sys.argv[2])
