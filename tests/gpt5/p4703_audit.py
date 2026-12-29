"""Read-only technical and 55-margin verification independent of the score module."""
from p4703_panel import *
import json
def verify_tag(tag):
    root=R/tag[0]
    for name,digest in read(root/'done.json').items():assert sha(root/name)==digest
    assert read(root/'plan.json')['seal']==sha(R/'seal.json')
    assert read(R/'diagnostic_lock.json')['hash']==sha(R/'diagnostic.md')
    assert (R/'diagnostic_lock.json').stat().st_mtime_ns<(root/'arms.npz').stat().st_mtime_ns
    doc=read(R/f'{tag}.json')
    assert doc==material(tag)
    rows=doc['rows']
    t=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    for r in rows+doc['cal']:assert t.encode(r['text']).ids==r['ids']
    j=np.array([n for n,r in enumerate(rows[::2]) if r['chosen']])
    assert len(j)==512
    for i,r in enumerate(rows[::2]):
        other=rows[2*(i^1)]
        assert [j0 for j0,(x,y)in enumerate(zip(r['ids'],other['ids']))if x!=y]==[len(r['ids'])-11]
        assert r['ids'][-10:]==rows[0]['ids'][-10:]
        assert rows[(i+32)%1024*2]['frame']==r['frame']
    assert max(read(root/'audit.json')['errors'].values())<.005
    pre=np.load(prev02/tag[0]/'arms.npz')
    a=dict(np.load(root/'arms.npz'))
    assert len(a)==15 and all(np.isfinite(v).all()for v in a.values())
    assert np.max(np.abs(a['base']-pre['base'][2048:]))<.005
    assert np.max(np.abs(a['base'][::2]-a['baseReplay']))<.005
    assert np.max(np.abs(a['naturalSix']-pre['otherSix']))<.005
    s=read(R/f'{tag}_stats.json')['all']
    low,high=np.triu_indices(11,1)
    def gap(z):return z[:,low].astype(float)-z[:,high]
    def power(z):return np.square(z).sum()
    def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7,rtol=2e-6)
    v={k:gap(z)-gap(a['baseReplay'])for k,z in a.items()if k!='base'}
    v['target']=gap(a['base'][1::2])-gap(a['baseReplay'])
    for key,ix in [('on',j),('off',j^1)]:
        d=v['target'][ix];e=power(d)
        for k,z in v.items():
            u=s[key]['effect'][k]
            eq(1-power(z[ix]-d)/e,u['R'][0])
            eq(np.sum(z[ix]*d)/e,u['p'][0])
            eq(np.sqrt(power(z[ix]-d)/(11*11*len(ix))),u['rmse'])
        eq(power((v['joint']-v['direct']-v['indirect'])[ix])/e,s[key]['test']['interaction'][0])
    for k,z in v.items():
        if k!='baseReplay':eq(power(z[j^1])/power(z[j]),s['suppress'][k][0])
    A,B,C,D=power(v['indirect'][j]),power(v['opposite'][j^1]),power(v['opposite'][j]),power(v['indirect'][j^1])
    eq(B/A,s['suppress']['fixedOn'][0]);eq(D/C,s['suppress']['fixedOff'][0])
    dt=read(R/f'{tag}_detail.json')
    eq(dt['receiver'][0]*dt['source'][0],D/A)
    trace=read(R/f'{tag}_trace.json')
    tr=np.load(root/'trace.npz')
    for k,r in trace.items():
        u=np.stack([tr[str(block)+'_'+k]for block in range(14,describe(tag)['blocks'])]).astype(float)
        eq(u[:,j^1,0].sum()/u[:,j,0].sum(),r['read']['ratio'][0])
        eq(u[:,j,2].sum()/u[:,j,1].sum(),r['read']['on']['projection'][0])
    assert len([json.loads(x)for x in (R/f'{tag}_cases.jsonl').read_text('utf8').splitlines()])==1024
    print(tag,'PASS 2048 rows, 14 arms, 55 gaps, trace and suppression',read(root/'audit.json')['errors'])
if __name__=='__main__':
    old.verify(R/'seal.json')
    if (R/'final.json').exists():old.verify(R/'final.json')
    for tag in sys.argv[1:]or MODELS:verify_tag(tag)
