"""Post-hoc, zero-GPU, descriptive-only extras on the archived B-step data (no thresholds, nothing feeds the verdict).
1 sham floor of dM; 2 nomination overlap across disjoint object halves; 3 attribution-profile agreement across halves;
4 T3 components for T2 groups; 5 pool overlap (C0 preview)."""
import io, json
from pathlib import Path
import numpy as np
from scipy import stats
OUT = Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_strong_unit_community_v1')
LAYERS = list(range(27, 40)); COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()
rep = []
def say(s): rep.append(s)
with np.load(OUT / 'grad-raw.npz', allow_pickle=False) as z:
    pool = z['pool']; A = z['A'].astype(np.float32); sM = z['sM'].astype(np.float32); ids = z['case_ids'].tolist()
with np.load(OUT / 'scan-raw.npz', allow_pickle=False) as z:
    S = z['scores'].astype(np.float32); TOP = z['top']; KL = z['kl'].astype(np.float32)
names = json.loads((OUT / 'arm-names.json').read_text(encoding='utf-8'))
nom = json.loads((OUT / 'nomination.json').read_text(encoding='utf-8'))
rows = [json.loads(x) for x in io.open(OUT / 'case_results.jsonl', encoding='utf-8').read().splitlines() if x.strip()]
assert [r['case_id'] for r in rows] == ids and names[0] == 'base'
C = len(rows); ar = np.arange(C); idx = lambda nm: names.index(nm)
fam = np.array([r['family_id'] for r in rows]); frame = np.array([r['frame'] for r in rows])
base = S[0]; win = base.argmax(1); tmp = base.copy(); tmp[ar, win] = -np.inf; rival = tmp.argmax(1); Mb = base[ar, win] - base[ar, rival]
def dM(a):
    X = S[a]; return (X[ar, win] - X[ar, rival]) - Mb
say('# 1 sham floor of dM (logit)')
say('|arm|median abs dM|p95 abs dM|max abs dM|share abs<=0.125|share abs<=0.25|max KL|'); say('|---|---|---|---|---|---|---|')
sh = [i for i, n in enumerate(names) if n.startswith('sham@')]
for i in sh:
    d = np.abs(dM(i)); say(f'|{names[i]}|{np.median(d):.3f}|{np.quantile(d,.95):.3f}|{d.max():.3f}|{(d<=0.1251).mean():.3f}|{(d<=0.2501).mean():.3f}|{KL[i].max():.4f}|')
allr = [i for i, n in enumerate(names) if n.startswith('rem:') or n.startswith('remc')]
D = np.concatenate([dM(i) for i in allr]); q = np.abs(D) * 8
say(f'rem/remc arms: n={len(D)}, share of values within 1e-3 of a multiple of 1/8: {(np.abs(q-np.round(q))<8e-3).mean():.4f}; median abs dM {np.median(np.abs(D)):.3f}; share abs dM <= 0.2501: {(np.abs(D)<=0.2501).mean():.3f}')
say(f'baseline margin Mb: median {np.median(Mb):.3f}, p10 {np.quantile(Mb,.1):.3f}, p90 {np.quantile(Mb,.9):.3f}')
say('')
say('# 2 nomination overlap between disjoint object halves (32 units each)')
say('|layer|gp common/32|gm common/32|g5 common/32|always Jaccard|always sizes A/B|matched gp0 common/32|'); say('|---|---|---|---|---|---|---|')
for b in LAYERS[:-2]:
    k = str(b); L0 = nom['0']['layers'][k]; L1 = nom['1']['layers'][k]
    cm = lambda g: len(set(L0['groups'][g]) & set(L1['groups'][g]))
    a0 = set(L0['always']); a1 = set(L1['always'])
    m0 = len(set(L0['matched']['gp0']) & set(L1['matched']['gp0']))
    say(f'|B{b}|{cm("gp")}|{cm("gm")}|{cm("g5")}|{len(a0&a1)/len(a0|a1):.2f}|{len(a0)}/{len(a1)}|{m0}|')
say('')
say('# 3 attribution-profile agreement across halves (units in both always sets; mean s over each half; post-hoc)')
say('|layer|units|Spearman rho (sM)|Pearson r (sM)|sign agree of mean sM|Spearman rho (abs A)|p10/p90 of unit coverage|'); say('|---|---|---|---|---|---|---|')
import hashlib
qs = [json.loads(x) for x in io.open(OUT / 'questions.jsonl', encoding='utf-8').read().splitlines() if x.strip()]
seen = {q['family_id']: q['expected'] for q in qs}; size = {'A': 0, 'B': 0}; halves = {}
for col in COLORS:
    ids = [o for o in sorted(seen) if seen[o] == col]; ids.sort(key=lambda o: hashlib.sha256(('unaided-colour-strong-unit-community.v1|half|' + o).encode()).hexdigest())
    for o in ids:
        h = 'A' if size['A'] <= size['B'] else 'B'; halves[o] = h; size[h] += 1
assert len(halves) == 195 and abs(size['A'] - size['B']) <= 1, size
_sel = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))['analysis']['selection']
assert _sel['halves'] == halves, 'reconstructed halves differ from the frozen protocol'
cids = sorted(set(sum(_sel['choices'], [])))
hA = np.array([halves[f] == 'A' for f in fam]); hB = ~hA
for li, b in enumerate(LAYERS[:-2]):
    k = str(b); a0 = set(nom['0']['layers'][k]['always']); a1 = set(nom['1']['layers'][k]['always'])
    common = np.array(sorted(a0 & a1)); P = pool[:, li, :]
    def prof(mask):
        m = np.zeros((C, 17408), np.float32)
        np.put_along_axis(m, P, np.where(mask[:, None], sM[:, li, :], 0).astype(np.float32), 1); return m[:, common].mean(0)
    p0 = prof(hA); p1 = prof(hB)
    m0 = np.zeros((C, 17408), np.float32); np.put_along_axis(m0, P, A[:, li, :], 1)
    covA = (m0[:, common] > 0)[hA].mean(0); covB = (m0[:, common] > 0)[hB].mean(0)
    rho = stats.spearmanr(p0, p1).correlation if len(common) > 2 else float('nan')
    r = float(np.corrcoef(p0, p1)[0, 1]) if len(common) > 2 else float('nan')
    arho = stats.spearmanr(m0[:, common][hA].mean(0), m0[:, common][hB].mean(0)).correlation
    say(f'|B{b}|{len(common)}|{rho:.3f}|{r:.3f}|{(np.sign(p0)==np.sign(p1)).mean():.3f}|{arho:.3f}|{covA.mean():.2f}/{covB.mean():.2f} min {min(covA.min(),covB.min()):.2f}|')
say('')
say('# 4 T3 components for T2 groups (keep = only group + always set; al = only always set)')
say('|group|dM keep median abs|dM al median abs|colour rate keep/al|d keep-al [lo,hi]|sham-floor caveat|'); say('|---|---|---|---|---|---|')
con = json.loads((OUT / 'conclusion.json').read_text(encoding='utf-8'))
for g, v in con['groups'].items():
    if v['T2']:
        b = g.split(':')[0][1:]
        al = [i for i, n in enumerate(names) if n == f'al:{b}:0' or n == f'al:{b}:1']
        alc = np.mean([np.isin(TOP[i], cids).mean() for i in al])
        e = v['T3_vs_alone']
        say(f'|{g}|{v["dm_keep_abs_med"]:.3f}|{v["dm_alone_abs_med"]:.3f}|{v["colour_rate_keep"]:.3f}/{alc:.3f}|{e["d"]:.3f} [{e["lo"]:.4f},{e["hi"]:.4f}]|{"passes paired part" if (e["d"]>=0.2 and e["lo"]>0) else "fails paired part"}|')
say('')
say('# 5 candidate-pool overlap (C0 preview: strongest-k units of the answer position, activation based)')
same_obj = np.zeros((C, C), bool)
for f in set(fam.tolist()):
    m = np.flatnonzero(fam == f); same_obj[np.ix_(m, m)] = True
np.fill_diagonal(same_obj, False)
same_col = (win[:, None] == win[None, :]) & ~same_obj; diff = ~same_obj & ~same_col
def sets(li, k):
    p = pool[:, li, :]; a = A[:, li, :]
    if k == pool.shape[2]: return p
    return np.take_along_axis(p, np.argsort(-a, axis=1, kind='stable')[:, :k], 1)
def overlap(X):
    M = np.zeros((C, 17408), np.float32); M[np.repeat(ar, X.shape[1]), X.ravel()] = 1.
    return (M @ M.T) / X.shape[1]
say('|layer|k|same object (2 frames)|different object|same colour, different object|different colour|object ratio|colour ratio|'); say('|---|---|---|---|---|---|---|---|')
summary = {}
for li, b in enumerate(LAYERS):
    for k in (175, 871, 1358):
        O = overlap(sets(li, k)); so = float(O[same_obj].mean()); do = float(O[~same_obj].mean()); sc = float(O[same_col].mean()); dc = float(O[diff].mean())
        summary[f'B{b}'] = summary.get(f'B{b}', {}) | {str(k): dict(same_object=round(so, 3), different_object=round(do, 3), same_colour=round(sc, 3), different_colour=round(dc, 3))}
        say(f'|B{b}|{k}|{so:.3f}|{do:.3f}|{sc:.3f}|{dc:.3f}|{so/do:.2f}|{sc/max(dc,1e-9):.2f}|')
json.dump(dict(note='post-hoc descriptive extras, zero GPU, no threshold', nomination_overlap=summary, c0_preview=summary), io.open(OUT / 'posthoc-extras.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
io.open(OUT / 'posthoc-extras.md', 'w', encoding='utf-8').write('\n'.join(rep) + '\n')
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b_extras.txt', 'w', encoding='utf-8').write('\n'.join(rep))
print('ok', len(rep))
