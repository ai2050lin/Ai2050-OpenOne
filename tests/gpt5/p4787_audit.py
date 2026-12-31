"""Independent checks of selection scores, causal-prefix visibility, responses, and classifications."""
from p4787_stats import *
def audit(tag):
    p=R/tag;doc=read(R/f'{tag}.json')
    run=read(p/'plan.json');assert run['repair']==sha(R/'repair.json')
    data=output(tag);g=table(data)
    tr=np.load(p/'trace.npz')
    cfg=read(p/'audit.json')
    assert len(data)==sum(10+int(r['alias']>=0) if r['split']=='test' else 2 if r['split']=='alias'else 0 for r in rows)
    ids=np.load(p/'lock.npz')
    z=ids['zfit'].astype(float)
    assert all(rows[u]['split']=='fit'for u in ids['fit'])
    errors=[]
    for a in range(3):
        samples=[rows[i]for i in ids['fit'] if rows[i]['task']==a]
        sub=z[[rows[u]['task']==a for u in ids['fit']]]
        sub-=sub.mean(0,keepdims=True)
        s=np.zeros(z.shape[-1]);n=0
        for i,x in enumerate(samples):
            for j,y in enumerate(samples):
                if i!=j and x['value']==y['value']:
                    s+=sub[i,0]*sub[j,1];n+=1
        score=s/n*ids['norm']**2
        errors.append(float(np.max(abs(score-ids['scores'][a]))/(1+np.max(abs(score)))))
        assert set(np.argsort(-score)[:64])==set(ids['groups'][a])
        assert not set(ids['ctrl'][a]) & set(ids['groups'].ravel())
    assert max(errors)<.0001
    token=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    for i,r in enumerate(rows):
        for f,w in enumerate(r['texts']):
            assert token.encode(w).ids==doc['seq'][2*i+f]
            assert r['value'] not in r['name'].split()
    assert not {r['sid']for r in rows if r['split']=='fit'} & {rows[i]['sid']for i in test}
    for item in data:
        i=item['row'];a=item['arm']
        assert 1<=len(item['tokens'])<=20
        assert len(item['tokens'])==len(item['lp'])==len(item['logit'])==len(item['rival'])
        assert item['text']==token.decode(item['tokens'],skip_special_tokens=True)
        assert max(item['lp'])<.0001 and all(x>=y[1]for x,y in zip(item['logit'],item['rival']))
        assert item['stop'] in ['EOS','limit','boundary']
        if item['stop']=='limit':assert len(item['tokens'])==20
        if item['stop']=='boundary':assert re.search('[.!?。？！]|\n',item['text'].lstrip())
        if 'source'in item:
            u=data[item['source']];j=u['row']
            assert u['seq']==2*j and u['arm']=='natural'
            assert j==(i if a=='rephrase'else rows[i][a])
            assert rows[j]['task']==rows[i]['task']
            assert (rows[j]['value']==rows[i]['value'])==(a!='other')
    # Reconstruct Down columns from the original BF16 bytes, independently of runtime hooks.
    folder=MODELS[tag]
    name=f"model.layers.{doc['model']['blocks']-4}.mlp.down_proj.weight"
    file=folder/read(folder/'model.safetensors.index.json')['weight_map'][name]
    with file.open('rb') as f:
        size=int.from_bytes(f.read(8),'little')
        info=json.loads(f.read(size))[name]
    assert info['dtype']=='BF16'
    raw=np.memmap(file,mode='r',dtype='<u2',offset=8+size+info['data_offsets'][0],shape=tuple(info['shape']))
    keep=tr['keep'];W=(raw[:,keep].astype(np.uint32)<<16).view(np.float32).astype(float)
    assert np.max(abs(np.linalg.norm(W,axis=0)-ids['norm'][keep]))<1e-4
    where={int(j):i for i,j in enumerate(keep)}
    amp=[];diverged=[];actual=[]
    for k in range(2):
        d=np.load(p/f'dose{k}.npy')
        z=tr['z'+str(k)][2]
        lut=dict(zip(*tr['index'+str(k)]))
        for a in range(3):
            jj=[where[x] for x in ids['groups'][a]]
            aa=[g[i][j]['id'] for i in test if rows[i]['task']==a for j in ['off','equal']]
            value=np.linalg.norm(z[[lut[u]for u in aa]][:,jj]@W[:,jj].T,axis=1)
            actual.extend((abs(d[aa]-value)/(1+value)).tolist())
        for i in test:
            assert d[g[i]['natural']['id']]==0
            if k:assert d[g[i]['promptOnly']['id']]==0
            u=d[g[i]['off']['id']];v=d[g[i]['equal']['id']]
            # Only compare arms directly while their actual early histories are identical.
            target=amp if g[i]['off']['tokens'][:k]==g[i]['equal']['tokens'][:k] else diverged
            target.append(abs(float(u-v))/(1+float(u)))
            if not k:assert abs(float(d[g[i]['promptOnly']['id']]-u))<.0001
    assert max(amp)<.0001 and max(actual)<.0001
    for k in range(cfg['steps']):
        u=tr['z'+str(k)]
        assert np.isfinite(u).all() and np.max(abs(u[0]*u[1]-u[2]))<.03
        order,inv=tr['index'+str(k)]
        live=[i for i,item in enumerate(data) if k<=1 or len(item['tokens'])>k]
        assert order.tolist()==live
        a={}
        for i,j in zip(order,inv):
            key=(data[i]['seq'],*data[i]['tokens'][:k])
            assert a.setdefault(int(j),key)==key
    record=read(p/'stats.json');assert len(set(rows[i]['sid']for i in record['primary']['eligible']))==record['primary']['q']
    for label,ix in [('primary',primary),('all',test)]:
        part=record[label]
        assert part['eligible']==[i for i in ix if g[i]['natural']['label']=='target'and g[i]['first']['label']=='target']
        assert part['b']-part['c']==len(part['wrong']['off'])-len(part['wrong']['equal'])
    return dict(scores=max(errors),amp=max(amp),ownHistoryAmp=max(actual),differentHistory=len(diverged),
        crossHistoryGap=max(diverged or [0]),maxCheck=max(cfg['checks']),n=len(data),steps=cfg['steps'],
        ended=sum(item['stop']!='limit'for item in data),shortDonors=[i for i,item in enumerate(data)if 'source'in item and len(data[item['source']]['tokens'])==1],
        hash=sha(p/'done.json'),group=sha(p/'lock.npz'),plan=sha(p/'plan.json'))
if __name__=='__main__':
    for seal in ['seal','repair']:
        for f,h in read(R/(seal+'.json')).items():assert sha(ROOT/f)==h
    results={}
    for tag in sys.argv[1:] or MODELS:
        results[tag]=audit(tag)
        print(tag,str(results[tag])[:220])
    if not sys.argv[1:]:write(R/'audit.json',results)
