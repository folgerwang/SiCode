# Per node: the pipelines it dispatches (resolved to shader file + defines from CMakeLists.txt), the source of
# each variant with the inactive preprocessor branches removed, and the C++ call sites. All read from one commit
# so that the line numbers match the GitHub links.
import re
import subprocess

import os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
COMMIT = subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
GH = 'https://github.com/folgerwang/SiCode/blob/' + COMMIT + '/'
_cache = {}


def show(path):
    if path not in _cache:
        r = subprocess.run(['git', '-C', REPO, 'show', COMMIT + ':' + path], capture_output=True)
        _cache[path] = r.stdout.decode('utf-8').replace('\r\n', '\n').split('\n')
    return _cache[path]


PIPES = {}
for m in re.finditer(r'"([a-z0-9_]+)\|([a-z0-9_]+\.comp)\|([^"]*)"', '\n'.join(show('CMakeLists.txt'))):
    PIPES[m.group(1)] = (m.group(2), [d[2:] for d in m.group(3).split()])


def resolve(path, defines):
    """Lines (number, text) of a shader with the branches not taken under `defines` removed."""
    out, stack = [], []  # stack of [active, taken, parent_active]
    for no, line in enumerate(show(path), 1):
        s = line.strip()
        act = all(f[0] for f in stack)
        m = re.match(r'#\s*(ifdef|ifndef|if|elif|else|endif)\b\s*(.*)', s)
        if m:
            kind, arg = m.group(1), m.group(2).split('//')[0].strip()
            if kind in ('ifdef', 'ifndef', 'if'):
                if kind == 'if':
                    mm = re.fullmatch(r'defined\((\w+)\)', arg)
                    assert mm, (path, no, line)
                    v = mm.group(1) in defines
                else:
                    v = (arg in defines) == (kind == 'ifdef')
                stack.append([v, v, act])
            elif kind == 'elif':
                mm = re.fullmatch(r'defined\((\w+)\)', arg)
                assert mm, (path, no, line)
                f = stack[-1]
                f[0] = (not f[1]) and mm.group(1) in defines
                f[1] = f[1] or f[0]
            elif kind == 'else':
                f = stack[-1]
                f[0] = not f[1]
                f[1] = True
            else:
                stack.pop()
            continue
        if act:
            out.append((no, line))
    assert not stack, path
    # drop runs of blank lines
    res = []
    for no, line in out:
        if not line.strip() and (not res or not res[-1][1].strip()):
            continue
        res.append((no, line))
    return res


SRC = {}


def variant(pipe):
    f, d = PIPES[pipe]
    key = f + '|' + ' '.join(d)
    if key not in SRC:
        parts = [('shaders/' + f, resolve('shaders/' + f, d))]
        if f == 'q4_matmul.comp':  # the weight decoder it includes, for the same format
            parts.append(('shaders/q4_codec.glsl', resolve('shaders/q4_codec.glsl', d)))
        SRC[key] = dict(file='shaders/' + f, defines=d,
                        parts=[dict(path=p, url=GH + p, lines=[[n, t] for n, t in ls]) for p, ls in parts])
    return key


def find(path, needle, nth=0):
    hits = [i for i, l in enumerate(show(path), 1) if needle in l]
    assert len(hits) > nth, (path, needle)
    return hits[nth]


VK = 'src/qwen4_vk.cpp'
# node id -> (pipelines, [(label, file, needle, nth)])
SPEC = {
    'emb': ([], [('forward_chunk: embedding rows and upload', VK, 'void forward_chunk(', 0)]),
    'x0': ([], [('the layer loop', VK, 'hc_mix(g.hc_attn, x_.addr(), n);', 0)]),
    's1': (['q4_hc_step'], [('hc_mix()', VK, 'void hc_mix(', 0), ('dispatch', VK, 'gpu_.dispatch("q4_hc_step"', 0)]),
    'd1': (['q4_matmul_wide_q8'], [('call', VK, '"hc_down"', 0), ('mat(): picks the pipeline', VK, 'void mat(', 0)]),
    'u1': (['q4_matmul_q8'], [('call', VK, '"hc_up"', 0), ('mat(): picks the pipeline', VK, 'void mat(', 0)]),
    'm1': (['q4_hc_mix'], [('dispatch', VK, 'gpu_.dispatch("q4_hc_mix"', 0)]),
    'qkv': (['q4_matmul_q8'], [('deltanet()', VK, 'void deltanet(', 0), ('call', VK, '"dn_qkv"', 0)]),
    'zab': (['q4_matmul_q8', 'q4_matmul_wide_q8', 'q4_matmul_wide_f32'], [('dn_z', VK, '"dn_z"', 0), ('dn_alpha', VK, '"dn_alpha"', 0), ('dn_beta', VK, '"dn_beta"', 0)]),
    'conv': (['conv1d_snap'], [('dispatch', VK, '"conv1d_snap"', 0)]),
    'dn': (['deltanet_tiled_snap'], [('dispatch', VK, '"deltanet_tiled_snap"', 0)]),
    'gn': (['gated_norm_sigmoid'], [('dispatch', VK, 'gpu_.dispatch("gated_norm_sigmoid"', 0)]),
    'dno': (['q4_matmul_q8'], [('call', VK, '"dn_out"', 0)]),
    'aq': (['q4_matmul_q8'], [('attention()', VK, 'void attention(', 0), ('call', VK, '"attn_q"', 0)]),
    'akv': (['q4_matmul_q8'], [('attn_k', VK, '"attn_k"', 0), ('attn_v', VK, '"attn_v"', 0)]),
    'rope': (['qk_norm_rope_kv16'], [('dispatch', VK, 'gpu_.dispatch("qk_norm_rope_kv16"', 0)]),
    'att': (['attention_kv16', 'attention_qsa_kv16'], [('dispatch', VK, 'gpu_.dispatch("attention_kv16"', 0), ('sparse variant', VK, 'gpu_.dispatch("attention_qsa_kv16"', 0)]),
    'ac': (['attn_combine'], [('dispatch', VK, 'gpu_.dispatch("attn_combine"', 0)]),
    'ao': (['q4_matmul_q8'], [('call', VK, '"attn_o"', 0)]),
    's2': (['q4_hc_step'], [('hc_mix(), combine = true', VK, 'void hc_mix(', 0), ('call in the layer loop', VK, 'hc_mix(g.hc_ffn, x_.addr(), n, true);', 0)]),
    'd2': (['q4_matmul_wide_q8'], [('call', VK, '"hc_down"', 0)]),
    'u2': (['q4_matmul_q8'], [('call', VK, '"hc_up"', 0)]),
    'm2': (['q4_hc_mix'], [('dispatch', VK, 'gpu_.dispatch("q4_hc_mix"', 0)]),
    'ro': (['q4_matmul_wide_f32'], [('moe()', VK, 'void moe(', 0), ('call', VK, '"router"', 0)]),
    'rt': (['moe_route'], [('dispatch', VK, 'gpu_.dispatch("moe_route"', 0)]),
    'cp': ([], [('copies and the wait', VK, 'gpu_.copy(sel_.b, sel_.off, hsel_', 0)]),
    'tab': ([], [('split into cached and missed', VK, '// split the selections into cached (GPU) and other (CPU) experts', 0),
                 ('choice of the experts copied now', VK, 'const bool xd = direct && !xmiss_.empty();', 0)]),
    'ar': ([], [('copies recorded', VK, 'for (const XCopy& c : xcopies_) gpu_.copy(xarena_[l]', 0), ('arena built', VK, 'xarena_.push_back(b);', 0)]),
    'sg': (['q4_matmul_wide_f32', 'q4_matmul_q8_swiglu'], [('shared_gate', VK, '"shared_gate"', 0), ('mat_swiglu()', VK, 'void mat_swiglu(', 0)]),
    'eg': (['q4_expert_q4k_swiglu', 'q4_expert_q5k_swiglu', 'q4_expert_q8_swiglu'], [('dispatch', VK, 'gpu_.dispatch((gemm ? g.gemm_up : g.pipe_up).c_str()', 0)]),
    'sd': (['q4_matmul_q8'], [('call', VK, '"shared_down"', 0)]),
    'ed': (['q4_expert_q51', 'q4_expert_q8'], [('dispatch', VK, 'gpu_.dispatch((gemm ? g.gemm_down : g.pipe_down).c_str()', 0)]),
    'cg': ([], [('jobs built in moe()', VK, '// CPU: the other experts, straight from the mapped weights', 0),
                ('Q4_K / Q5_K fused dot', 'src/quant.cpp', 'float dot_q45_k(', 0), ('run_jobs(): threads and row blocks', 'src/quant.cpp', 'void run_jobs(', 0)]),
    'cd': ([], [('Q5_1 fused dot', 'src/quant.cpp', 'float dot_q5_1(', 0), ('Q8_0 dot', 'src/quant.cpp', 'float dot_q8_0(', 0),
                ('pack to 16-bit floats', VK, 'f32_to_f16_vec(cy_f32_.data()', 0)]),
    'up': ([], [('copies recorded', VK, '// GPU: upload fp16 CPU rows + row_ids', 0)]),
    'cb': (['q4_moe_combine_hc'], [('dispatch', VK, 'gpu_.dispatch("q4_moe_combine_hc"', 0)]),
    'nx': ([], [('the layer loop', VK, 'hc_mix(g.hc_attn, x_.addr(), n);', 0)]),
    'hm': (['q4_hc_step', 'q4_matmul_wide_q8', 'q4_matmul_q8', 'q4_hc_mix'], [('call', VK, 'hc_mix(hc_head_', 0)]),
    'lm': (['q4_matmul_q8'], [('call', VK, '"lm_head"', 0)]),
    'lc': ([], [('copy and wait', VK, 'gpu_.copy(logits_.b, logits_.off, hlog_', 0)]),
    'sm': ([], [('speculative pass with snapshots', VK, 'void forward_chunk(', 0)]),
    'm_a': (['add_rmsnorm', 'q4_hc_norm'], [('mtp_run()', VK, 'void mtp_run(', 0)]),
    'm_b': (['q4_hc_cat', 'q4_matmul_q8'], [('q4_hc_cat', VK, 'gpu_.dispatch("q4_hc_cat"', 0), ('mtp_eh', VK, '"mtp_eh"', 0)]),
    'm_c': (['q4_hc_norm', 'q4_hc_combine', 'attention_kv16'], [('mtp_run()', VK, 'void mtp_run(', 0)]),
    'm_d': (['q4_matmul_q8'], [('call', VK, '"mtp_head"', 0)]),
}


def node_sources(nid):
    pipes, calls = SPEC[nid]
    return dict(
        pipes=[dict(name=p, key=variant(p), file='shaders/' + PIPES[p][0], defines=PIPES[p][1], url=GH + 'shaders/' + PIPES[p][0]) for p in pipes],
        calls=[dict(label=lab, file=f, line=find(f, needle, nth), url='%s%s#L%d' % (GH, f, find(f, needle, nth))) for lab, f, needle, nth in calls])
