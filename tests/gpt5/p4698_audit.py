"""Read-only local audit. Recompute all colour contrasts from pairwise gaps without centering."""
from p4698_panel import *
from pathlib import Path
def validate(tag):
    g=read(R/'groups.json')
    t=read(R/f'{tag}.json')
    rows=t['rows']; edges=t['edges']
    out=R/tag[0]
    plan=read(out/'plan.json')
    assert plan['seal']==sha(R/'seal.json') and t['model']==describe(tag)
    assert len(g)==56 and len(rows)==5376 and len(edges)==len(rows)
    assert len(set(a['word']for a in rows))==224
    for i,row in enumerate(rows):
        idx=i//96;f=i//4%24
        assert row['frame']==f and row['quartet']==idx and g[idx]['new']==(idx<40)
        assert row['word']==g[idx]['words'][i%4]
        assert edges[i]==[i,i^1]
        if f%2:assert rows[i-4]['ids']==row['ids'] and row['gap']==2
        if f<16:assert len(row['ids'])==len(rows[idx*96]['ids'])
        if i%4==0:
            words=[r['ids'][r['lo']:r['hi']]for r in rows[i:i+4]]
            assert len(set(map(len,words)))==1
            for j,v in enumerate(words):
                for u in words[:j]:assert not set(u).intersection(v)
    for i,j in t['swaps']:
        a,b=rows[i],rows[j]
        assert a['obj']==b['obj'] and a['frame']^b['frame']==3
        assert len(a['ids'])+a['gap']==len(b['ids'])+b['gap']
    lock=read(out/'sealed.json')
    assert not 'arms.npz' in lock['hashes']
    for src in [lock['hashes'],read(out/'done.json')]:
        for k,v in src.items():assert sha(out/k)==v
    log=(out/'progress.log').read_text('utf8')
    assert log.index(' B13 ')<log.index(' locked ')<log.index(' B14 ')<log.index(' complete ')
    stats=read(R/f'{tag}_stats.json')
    assert max(stats['controls'].values())<.005
    assert max(read(out/'audit.json')['errors'].values())<.005
    assert read(out/'audit.json')['windows']['dynamic']==[14,t['model']['blocks']]
    arm=np.load(out/'arms.npz');pred=np.load(out/'blind.npz')
    def gap(v):return np.stack([v[...,i]-v[...,j] for i in range(11) for j in range(i+1,11)],-1)
    for k in pred.files:
        if not k.endswith('_55'):np.testing.assert_allclose(gap(pred[k]),pred[k+'_55'],atol=1e-8)
    for prefix,num in [('',24),('swap',4)]:
        a,b,c,d=[gap(arm[prefix+key].astype(float).reshape(56,num,4,11)[:40]) for key in ('base','dynamic','end6','end12')]
        ss=lambda v:(v**2).sum((0,2,3))
        advantage=(ss(b-d)-ss(b-c))/ss(b-a)
        if prefix:
            ref=stats['window']['bridge']['cells']
            np.testing.assert_allclose([advantage[::2].mean(),advantage[1::2].mean()],[ref[1][0],ref[2][0]],atol=1e-7)
        else:
            np.testing.assert_allclose(advantage,[r['W'][0]for r in stats['window']['rows']],atol=1e-7)
            for i,bit in enumerate(('1000','0100','0010','0001')):
                v=np.moveaxis(advantage[:16].reshape(2,2,2,2),i,0)
                assert abs(v[1].mean()-v[0].mean()-stats['window']['factors'][bit][0])<1e-7
    for case,stride,key in [('main',1,'dynamic'),('alt',2,'alt')]:
        select=lambda x:x.reshape(56,24,4,11)[:40,:16].reshape(-1,11).astype(float)
        x=select(arm['base']);y=x[np.arange(len(x))^stride];z=select(arm[key])
        order=np.sort(y,axis=1)
        weak=order[:,-1]<=order[:,-2]+1
        assert int(weak.sum())==stats[case]['low']
        a=select(pred['jointBase']);b=a[np.arange(len(x))^stride]
        for k in (['joint','donor','add']if case=='main'else ['joint','donor']):
            c=select(pred['alt' if case=='alt' else 'joint'])if k=='joint'else b if k=='donor' else select(pred['add'])
            m=stats[case]['models'][k]
            assert abs(abs(gap(z)-gap(c)).mean()-m['mae'])<1e-7
            e=(z-c).reshape(40,16,4,11)
            assert abs(abs(gap(e-e.mean((0,2),keepdims=True))).mean()-m['individual'])<1e-7
            for typ,mask in [('all',np.ones(len(x),bool)),('low',weak)]:
                count=dict(strict=0,changes=0,thirdTP=0,thirdFP=0,third=0,thirdExact=0)
                for i,j,l,r,s,u in zip(*(v[mask].argmax(1).tolist() for v in (x,y,z,a,b,c))):
                    third=len({i,j,l})==3
                    guess=len({r,s,u})==3
                    count['changes']+=i!=l
                    count['strict']+=i!=l and i==r and l==u
                    count['third']+=third
                    count['thirdTP']+=third and guess
                    count['thirdFP']+=not third and guess
                    count['thirdExact']+=third and (i,j,l)==(r,s,u)
                assert all(m[typ][k]==v for k,v in count.items())
    extra=R/f'{tag}_cross.json'
    if extra.exists():
        # Alternate formula for each 2x2 table: +/- one quarter of the double difference.
        f,v=[select(arm[k])for k in ('dynamic','alt')]
        i=np.arange(len(f)); j=i^3
        interaction=((f-v)+(f-v)[j])/4
        stripped=np.concatenate([f-interaction,v+interaction])
        full=np.concatenate([f,v])
        change=(stripped.argmax(1)!=full.argmax(1))
        doc=read(extra)
        assert doc['all']==[int(change.sum()),len(change)]
        supply=np.concatenate([x[i^1],x[i^2]])
        share=2*np.square(gap(interaction)).sum()/np.square(gap(full-supply)).sum()
        assert abs(share-doc['byPart']['interaction']['correction'][0])<1e-7
    geo=R/f'{tag}_geometry.json'
    if geo.exists():
        d=read(geo)['parts']
        for key in ('diagonal','cache','state'):
            assert abs(d['scale'][key][0]+d['angularCost'][key][0]-stats['window']['bridge'][key][0])<1e-7
    print(tag,'PASS',len(rows),len(t['swaps']),plan['start'],lock['time'],log.splitlines()[-1],flush=True)
if __name__=='__main__':
    if (R/'final.json').exists():old.verify(R/'final.json')
    old.verify(R/'seal.json')
    for tag in sys.argv[1:] or MODELS:validate(tag)
