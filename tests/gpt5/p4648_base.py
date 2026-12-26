from p4645_score import *
import itertools

X = P/'p4648'
TEMPLATE = "\nThe flower colour commonly observed is"

def order48(value):
    return hashlib.sha256(f'p4648-{value}'.encode()).hexdigest()

def prepare():
    check_write(X, 4 << 30)
    assert not (X/'seal.json').exists()
    old_files = read(Y/'final.json')['files']
    assert all(sha(ROOT/k) == h for k, h in old_files.items())
    inherited = read(Y/'seal.json')
    for key, h in inherited.items():
        if 'model-' in key:
            print(time.strftime('%T'), key, flush=True)
            assert sha(ROOT/key) == h
    panel = read(Y/'panel.json')
    rows = panel['rows']
    for tag, folder in [('qwen', Q), ('glm', G)]:
        tok = Tokenizer.from_file(str(folder/'tokenizer.json'))
        tail = tok.encode(TEMPLATE, add_special_tokens=False).ids
        for row in rows:
            d = row[tag]
            ids = tok.encode('Species record\n' + row['names'][0] + TEMPLATE).ids
            assert d['ids'][1][:d['e']] + tail == ids
            d['ids'].append(ids)
    groups = defaultdict(list)
    for i,j in panel['pairs']:
        if not rows[i]['train']:
            groups[rows[i]['genus'], rows[i]['qwen']['e'], rows[i]['glm']['e']].append([i,j])
    result = []
    for key, ring in sorted(groups.items()):
        if len(ring) < 4:
            continue
        vertices = sorted(i for i,j in ring)
        if max(len(rows[i][tag]['ids'][2]) for i in vertices for tag in ('qwen','glm')) > 22:
            continue
        assert vertices == sorted(j for i,j in ring)
        ring.sort(key=lambda u: order48(u))
        used = {tuple(sorted(e)) for e in ring}
        chords = [e for e in itertools.combinations(vertices,2) if e not in used]
        chords.sort(key=order48)
        chords = chords[:2*len(ring)]
        if not chords:
            continue
        def add_control(edge):
            a,b = edge
            c = min((v for v in vertices if v not in edge),key=lambda v: order48((a,b,v)))
            return [a,b,c]
        result.append(dict(key=key, vertices=vertices, tree=list(map(add_control,ring[1:])), closing=ring[0], chords=list(map(add_control,chords))))
    write(X/'panel.json',dict(rows=rows,groups=result))
    files = {k:h for k,h in inherited.items() if 'model-' in k}
    paths = [Y/'final.json',Y/'seal.json',X/'panel.json',X/'protocol.md', *X.parent.parent.glob('p4648*.py')]
    files.update({str(k.relative_to(ROOT)):sha(k) for k in paths})
    write(X/'seal.json',files)
    print('groups, families, nodes, trees, chords',len(result),
          len({rows[g['vertices'][0]]['family'] for g in result}),
          sum(len(g['vertices']) for g in result),sum(len(g['tree']) for g in result),sum(len(g['chords']) for g in result))
def valid48(tag):
    path = X/(tag+'1')
    assert all(sha(path/k) == h for k,h in read(path/'done.json').items())
    assert sha(path/'pred.npz') == read(path/'lock.json')['pred']
    assert sha(path/'lock.json') == read(path/'opened.json')['hash']
    assert read(path/'lock.json')['time'] < read(path/'opened.json')['time']
    return path

def launch48(fn):
    old.L = X
    log = s.log
    def monitor(stage, percentage):
        t.cuda.empty_cache()
        log(stage+' rss-free-commitMiB='+str(mem()), percentage)
    s.log = monitor
    def run():
        for path,h in read(X/'seal.json').items():
            if 'model-' not in path:
                assert sha(ROOT/path) == h, path
        s.init_scores()
        fn(read(X/'panel.json'), 28 if s.tag=='qwen' else 26)
    old.start(run)
if __name__ == '__main__':
    prepare()

