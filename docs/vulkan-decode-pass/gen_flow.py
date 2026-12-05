# Writes index.html: the node graph of a Vulkan decode pass (layout below, hover text in flow_details.py, shader
# sources and line links in flow_sources.py, page template flow_page.html). Run: python gen_flow.py
import html
import os
import sys

HOSTX, HOSTW = 20, 250
GX0, COLW, GAP = 310, 190, 46
W = GX0 + 4 * COLW + 3 * GAP + 20
LH = 15


def N(id, col, title, lines, meta='', kind='gpu', span=1):
    return dict(id=id, col=col, title=title, lines=lines, meta=meta, kind=kind, span=span)


rows = [
    ('Start of a pass (1 confirmed token + up to 3 drafted ones, n = 4)', [
        N('emb', 'H', 'token embedding', ['decodes the n embedding rows', 'from the GGUF (AVX-512)'], 'host, once per pass', 'host'),
        N('x0', 0, 'x_  (residual streams)', ['4 parallel streams per token,', 'x_[n][4][2560] floats in VRAM;', 'every layer reads and updates it'], 'copy from host buffer hx_', 'data', 2),
    ]),
    ('1 · Stream mixer before the sequence block (hc_attn)', [
        N('s1', 0, 'q4_hc_step', ['per (token, stream): RMS norm', 'x * w[s] -> xnorm_; and the', 'injection logits inj[t][s][j]'], '6.3 us · 256 threads per stream', 'small'),
        N('d1', 1, 'hc_down', ['320 x 10240 Q8_0 matrix:', 'all 4 normed streams -> 320', 'values per token, scaled 1/4'], '13.6 us · 3.3 MB of weights', 'mat'),
        N('u1', 2, 'hc_up', ['10240 x 320 Q8_0 matrix:', '320 values -> a gate for each', 'element of each stream'], '9.8 us · 3.3 MB', 'mat'),
        N('m1', 3, 'q4_hc_mix', ['xn_[t] = mean over streams of', 'xnorm_ * sigmoid(gate_):', 'the block input, [n][2560]'], '4.1 us', 'small'),
    ]),
    ('2 · Sequence block: DeltaNet in 36 layers (left), attention in 12 layers (right)', [
        N('qkv', 0, 'dn_qkv', ['10240 x 2560 Q8_0: query, key', 'and value channels of the', 'recurrent layer'], '35.6 us · 26 MB', 'mat'),
        N('zab', 1, 'dn_z · dn_alpha · dn_beta', ['output gate z (Q8_0) and the', 'per-head decay / write-strength', 'inputs (16 rows each)'], '22.7 + 4.7 + 4.2 us', 'mat'),
        N('aq', 2, 'attn_q', ['query projection plus the', 'output-gate half, Q8_0'], '43 us', 'mat'),
        N('akv', 3, 'attn_k · attn_v', ['key and value projections', 'of the n new tokens'], '6 + 5 us', 'mat'),
    ]),
    (None, [
        N('conv', 0, 'conv1d_snap', ['causal depthwise conv + SiLU', 'over qkv, keeps the last K-1', 'inputs per channel as state'], '5.2 us · state in VRAM', 'state'),
        N('dn', 1, 'deltanet_tiled_snap', ['per head: decay the key-value', 'memory, write the new pair,', 'read with the query (delta rule)'], '12.4 us · memory per head', 'state'),
        N('rope', 2, 'qk_norm_rope_kv16', ['normalises q and k, rotates by', 'position, appends k and v to', 'the K/V cache as 16-bit floats'], '5 us · writes K/V cache', 'state'),
        N('att', 3, 'attention_kv16', ['every head scores the whole', 'cache, split into chunks of', '256 keys run in parallel'], '14.6 us · grows with context', 'state'),
    ]),
    (None, [
        N('dno', 0, 'dn_out', ['output projection Q8_0', '-> mix_[n][2560], the block', 'output'], '26 us', 'mat'),
        N('gn', 1, 'gated_norm_sigmoid', ['RMS norm per head, times', 'sigmoid-like gate from z_'], '4.2 us', 'small'),
        N('ao', 2, 'attn_o', ['output projection Q8_0', '-> mix_[n][2560], the block', 'output'], '24 us', 'mat'),
        N('ac', 3, 'attn_combine', ['merges the chunk results of a', 'head (softmax over all keys),', 'applies the output gate'], '4 us', 'small'),
    ]),
    ('3 · Stream mixer before the experts (hc_ffn)', [
        N('s2', 0, 'q4_hc_step  (+ combine)', ['first x_[t][s] += 2 sigmoid(', 'inj/4) * mix_, then norm and', 'new injection logits'], '6.3 us · 3 old dispatches in 1', 'small'),
        N('d2', 1, 'hc_down', ['same as in step 1, with this', "mixer's own matrix"], '13.6 us · 3.3 MB', 'mat'),
        N('u2', 2, 'hc_up', ['gates per stream element'], '9.8 us · 3.3 MB', 'mat'),
        N('m2', 3, 'q4_hc_mix', ['xn_ = input of the experts,', '[n][2560]'], '4.1 us', 'small'),
    ]),
    ('4 · Routing, then the only host wait of the layer', [
        N('tab', 'H', 'expert tables', ['splits the 10 x n selections:', 'cached -> GPU table; missed ->', 'hottest ~40% copied to the', 'card now, the rest to the CPU'], 'after submit + wait · 4 us', 'host'),
        N('cp', 1, 'copy to host', ['sel_ (40 ids) and xn_ (n x', '2560 floats) into host-visible', 'buffers hsel_, hxn_'], 'ends submission A', 'copy'),
        N('rt', 2, 'moe_route', ['softmax over 512 logits, top', '10 experts per token and their', 'renormalised weights selw_'], '8.4 us', 'small'),
        N('ro', 3, 'router', ['512 x 2560 float matrix:', 'one logit per expert'], '9 us · 5 MB', 'mat'),
    ]),
    ('5 · Experts: GPU (cached and copied experts) and CPU (the other missed experts) work at the same time', [
        N('cg', 'H', 'CPU experts: gate, up', ['16 threads, fused AVX-512 dots', 'on Q4_K rows straight from the', 'mapped GGUF, then silu(g) * u'], '~98 us per missed expert, both halves', 'host'),
        N('ar', 0, 'arena -> VRAM copies', ['missed experts picked for the', 'card: 3 MB each from host RAM', 'into a cache slot or scratch'], '64 us each; their kernels run after', 'copy'),
        N('sg', 1, 'shared_gate · shared SwiGLU', ['the always-on shared expert:', 'its scalar gate and', 'silu(gate x) * (up x)'], '5 + 9.8 us', 'mat'),
        N('eg', 2, 'q4_expert_q4k_swiglu', ['one workgroup per (expert, 8', 'rows): 640 x 2560 gate and up,', 'Q4_K decoded in the shader'], '53 us · ~46 MB for ~25 experts', 'mat', 2),
    ]),
    (None, [
        N('cd', 'H', 'CPU experts: down', ['2560 x 640 Q5_1 / Q8_0 rows,', 'result packed to 16-bit floats', 'into the upload buffer hcy_'], 'the host continues when this is done', 'host'),
        N('sd', 1, 'shared_down', ['shared expert output', 'sy_[n][2560]'], '8.1 us', 'mat'),
        N('ed', 2, 'q4_expert_q51 / _q8', ['down projection of every', 'cached or copied expert row:', 'ey_[row][2560]'], '37 us · ~28 MB', 'mat', 2),
    ]),
    ('6 · Combine, written straight into the residual streams', [
        N('up', 0, 'upload', ['CPU rows hcy_ -> cy16_ and', 'the row table comb_ (which', 'row answers each selection)'], '2 small copies over the link', 'copy'),
        N('cb', 1, 'q4_moe_combine_hc', ['blk = sigmoid(sgate) * sy + sum of the 10 weighted expert', 'rows (GPU rows from ey_, CPU rows from cy16_);', 'x_[t][s] += 2 sigmoid(inj / 4) * blk for all 4 streams'], '11.6 us · first dispatch of the next submission A', 'small', 2),
        N('nx', 3, 'x_  -> next layer', ['back to step 1, 48 times'], '', 'data'),
    ]),
    ('After layer 48: output head', [
        N('sm', 'H', 'verify and sample', ['keeps each drafted token only', 'if it equals the token sampled', 'from these logits'], 'host · rolls state back on a miss', 'host'),
        N('lc', 0, 'copy logits', ['n x 248,320 floats to the', 'host buffer hlog_'], 'last wait of the pass', 'copy'),
        N('lm', 1, 'lm_head', ['248,320 x 2560 Q8_0 matrix,', 'one row of logits per token'], '0.45-0.72 ms · 636 MB', 'mat'),
        N('hm', 2, 'head mixer', ['q4_hc_step, hc_down, hc_up,', 'q4_hc_mix as in step 1: the', 'final norm of the model'], '~34 us', 'small', 2),
    ]),
    ('Draft block (MTP head), run after each pass to propose the next 3 tokens', [
        N('m_a', 0, 'add_rmsnorm · q4_hc_norm', ['norms the embedding of the', 'last token and the 4 streams', 'the trunk left for it'], '', 'small'),
        N('m_b', 1, 'q4_hc_cat · mtp_eh', ['joins (embedding | stream) and', 'projects 5120 -> 2560 per', 'stream: the block input'], '', 'mat'),
        N('m_c', 2, 'one more layer', ['steps 1-6 once, with attention', 'as the sequence block and its', 'own experts (layer index 48)'], 'same shaders', 'small'),
        N('m_d', 3, 'mtp_head', ['same 636 MB output matrix:', 'logits of the drafted token'], '0.44 ms per draft', 'mat'),
    ]),
]

edges = [
    ('emb', 'x0', 'hx_'), ('x0', 's1', 'x_'),
    ('s1', 'd1', 'xnorm_'), ('d1', 'u1', 'lo_'), ('u1', 'm1', 'gate_'),
    ('m1', 'qkv', ''), ('m1', 'zab', ''), ('m1', 'aq', ''), ('m1', 'akv', 'xn_'),
    ('qkv', 'conv', 'qkv_'), ('conv', 'dn', ''), ('zab', 'dn', 'a_, b_'), ('dn', 'gn', 'core_'), ('gn', 'dno', ''),
    ('aq', 'rope', 'qg_'), ('akv', 'rope', 'kb_, vb_'), ('rope', 'att', 'qo_'), ('att', 'ac', 'part_'), ('ac', 'ao', 'att_'),
    ('dno', 's2', 'mix_'), ('ao', 's2', 'mix_'),
    ('s2', 'd2', 'xnorm_'), ('d2', 'u2', 'lo_'), ('u2', 'm2', 'gate_'),
    ('m2', 'ro', 'xn_'), ('ro', 'rt', 'rlogits_'), ('rt', 'cp', 'sel_'), ('cp', 'tab', 'hsel_, hxn_'),
    ('tab', 'cg', 'missed'), ('tab', 'ar', ''), ('tab', 'eg', ''),
    ('cg', 'cd', 'act'), ('sg', 'sd', 'sact_'), ('eg', 'ed', 'act_'),
    ('cd', 'up', 'hcy_'), ('sd', 'cb', 'sy_, sgate_'), ('ed', 'cb', 'ey_'), ('up', 'cb', 'cy16_'), ('cb', 'nx', 'x_'),
    ('nx', 'hm', 'x_'), ('hm', 'lm', 'xn_'), ('lm', 'lc', 'logits_'), ('lc', 'sm', 'hlog_'),
    ('m_a', 'm_b', ''), ('m_b', 'm_c', 'mx_'), ('m_c', 'm_d', 'xn_'),
]

pos = {}
out = []
y = 64
bands = []
row_of = {}
for ri, (band, nodes) in enumerate(rows):
    if band:
        y += 22
        bands.append((band, y))
        y += 28
    h = max(30 + LH * len(n['lines']) + (LH if n['meta'] else 0) + 8 for n in nodes)
    for n in nodes:
        if n['col'] == 'H':
            x, w = HOSTX, HOSTW
        else:
            x = GX0 + n['col'] * (COLW + GAP)
            w = n['span'] * COLW + (n['span'] - 1) * GAP
        pos[n['id']] = (x, y, w, h)
        row_of[n['id']] = ri
        n['box'] = (x, y, w, h)
    y += h + 40
H = y + 4


# Where a node runs: (badge, sentence for the details)
BOTH = {
    'x0': 'The CPU fills the upload buffer; a copy command on the GPU moves it into VRAM.',
    'cp': 'A copy command on the GPU writes into host-visible memory; the CPU then waits for the submission and reads it.',
    'ar': 'The data is in host RAM (the arena); the GPU pulls it over PCIe with a copy command. No CPU thread touches the bytes.',
    'up': 'The CPU wrote the rows into a host-visible buffer; a copy command on the GPU moves them into VRAM.',
    'lc': 'A copy command on the GPU writes the logits into host-visible memory; the CPU waits and reads them.',
}


def where(n):
    if n['id'] in BOTH:
        return 'CPU + GPU', BOTH[n['id']]
    if n['kind'] == 'host':
        return 'CPU', 'Host CPU only' + (' (16 worker threads).' if n['id'] in ('cg', 'cd') else ' (the trunk thread).')
    return 'GPU', 'GPU only: recorded by the host, executed on the compute queue.'


def esc(s):
    return html.escape(s, quote=True)


svg = []
svg.append('<svg viewBox="0 0 %d %d" role="img" aria-label="Data flow of one layer of a decode pass through the compute shaders, the host steps beside it, the output head and the draft block">' % (W, H))
svg.append('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>')
svg.append('<rect class="lane host" x="%d" y="30" width="%d" height="%d" rx="10"/>' % (HOSTX - 10, HOSTW + 20, H - 36))
svg.append('<rect class="lane gpu" x="%d" y="30" width="%d" height="%d" rx="10"/>' % (GX0 - 14, W - GX0 + 8, H - 36))
svg.append('<text class="lanet" x="%d" y="50">Host CPU (trunk thread + 16 workers)</text>' % HOSTX)
svg.append('<text class="lanet" x="%d" y="50">GPU compute queue (Vulkan compute shaders, one dispatch per box)</text>' % GX0)
for band, by in bands:
    svg.append('<text class="band" x="%d" y="%d">%s</text>' % (GX0, by, esc(band)))

for a, b, lab in edges:
    ax, ay, aw, ah = pos[a]
    bx, by, bw, bh = pos[b]
    if row_of[a] == row_of[b]:
        if ax < bx:
            x1, x2 = ax + aw, bx
        else:
            x1, x2 = ax, bx + bw
        yy = ay + min(ah, bh) / 2
        svg.append('<path class="e" d="M%.0f %.0f H%.0f" marker-end="url(#ah)"/>' % (x1, yy, x2 + (-2 if x2 > x1 else 2)))
        if lab:
            svg.append('<text class="el" x="%.0f" y="%.0f" text-anchor="middle">%s</text>' % ((x1 + x2) / 2, yy - 6, esc(lab)))
    else:
        sx, sy = ax + aw / 2, ay + ah
        tx, ty = bx + bw / 2, by
        # keep fan-ins apart on the target's top edge
        if abs(sx - tx) > 2:
            tx = min(max(sx, bx + 18), bx + bw - 18) if (bx - 30 < sx < bx + bw + 30) else (bx + bw * (0.3 if sx < tx else 0.7))
        if abs(sx - tx) < 2:
            svg.append('<path class="e" d="M%.0f %.0f V%.0f" marker-end="url(#ah)"/>' % (sx, sy, ty - 2))
            if lab:
                svg.append('<text class="el" x="%.0f" y="%.0f">%s</text>' % (sx + 6, (sy + ty) / 2 + 4, esc(lab)))
        else:
            my = ty - 14
            svg.append('<path class="e" d="M%.0f %.0f V%.0f H%.0f V%.0f" marker-end="url(#ah)"/>' % (sx, sy, my, tx, ty - 2))
            if lab:
                svg.append('<text class="el" x="%.0f" y="%.0f">%s</text>' % (sx + 6, sy + 13, esc(lab)))

for band, nodes in rows:
    for n in nodes:
        x, yy, w, h = n['box']
        svg.append('<g class="n %s" data-id="%s" tabindex="0"><rect x="%d" y="%d" width="%d" height="%d" rx="7"/>' % (n['kind'], n['id'], x, yy, w, h))
        svg.append('<text class="t" x="%d" y="%d">%s</text>' % (x + 10, yy + 19, esc(n['title'])))
        wh = where(n)
        bw = {'GPU': 34, 'CPU': 34, 'CPU + GPU': 70}[wh[0]]
        svg.append('<rect class="wb w%d" x="%d" y="%d" width="%d" height="16" rx="8"/>' % (len(wh[0]), x + w - bw - 7, yy - 8, bw))
        svg.append('<text class="wt" x="%.0f" y="%d" text-anchor="middle">%s</text>' % (x + w - bw / 2 - 7, yy + 4, wh[0]))
        ty = yy + 19
        for ln in n['lines']:
            ty += LH
            svg.append('<text class="d" x="%d" y="%d">%s</text>' % (x + 10, ty, esc(ln)))
        if n['meta']:
            ty += LH + 3
            svg.append('<text class="m" x="%d" y="%d">%s</text>' % (x + 10, ty, esc(n['meta'])))
        svg.append('</g>')

# the two submission boundaries
def hline(after, text):
    x, yy, w, h = pos[after]
    ly = yy + h + 30
    return ly, text

svg.append('</svg>')

page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'flow_page.html'), encoding='utf-8').read()
page = page.replace('<!--SVG-->', '\n'.join(svg))
import json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flow_details import DETAILS
ids = [n['id'] for _, ns in rows for n in ns]
assert set(ids) == set(DETAILS), set(ids) ^ set(DETAILS)
import flow_sources
det = {n['id']: dict(DETAILS[n['id']], title=n['title'], kind=n['kind'], runs=where(n)[0] + ' - ' + where(n)[1], **flow_sources.node_sources(n['id'])) for _, ns in rows for n in ns}
page = page.replace('/*SOURCES*/', json.dumps(flow_sources.SRC).replace('</', '<\\/'))
page = page.replace('<!--COMMIT-->', flow_sources.COMMIT[:7]).replace('<!--TREE-->', flow_sources.GH.replace('/blob/', '/tree/'))
page = page.replace('/*DETAILS*/', json.dumps(det).replace('</', '<\\/'))
dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'index.html')
os.makedirs(os.path.dirname(dst), exist_ok=True)
open(dst, 'w', encoding='utf-8').write(page)
print('ok', W, H, len(page))
