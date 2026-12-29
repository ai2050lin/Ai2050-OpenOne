"""Read-only recomputation using 55 pairwise score margins, with test endpoint isolation checks."""
from p4702_panel import *
import json
l,h=np.triu_indices(11,1)
def gaps(a):return a[...,l].astype(float)-a[...,h]
def norm(a):return np.square(a).sum()
def eq(x,y):np.testing.assert_allclose(x,y,rtol=3e-6,atol=1e-7)
def audit(tag):
    path=R/tag[0]
    assert read(path/'plan.json')['seal']==sha(R/'seal.json')
    for k,v in read(path/'done.json').items():assert sha(path/k)==v
    lock=read(path/'forecast.json')
    for k,v in lock['files'].items():assert sha(path/k)==v
    assert (path/'forecast.json').stat().st_mtime_ns<=(path/'arms.npz').stat().st_mtime_ns
    assert read(R/'geometry_lock.json')['hash']==sha(R/'geometry_protocol.md')
    panel=read(R/'groups.json')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    doc=read(R/f'{tag}.json')
    rows=doc['rows']
    assert doc['model']==describe(tag)
    assert len(set(w for q in panel for w in [*q['words'],q['ref']]))==192
    for q in panel:
        parts=[tok.encode(' '+w,add_special_tokens=False).ids for w in [*q['words'],q['ref']]]
        assert len(set(sum(parts,[])))==6 and all(len(p)==2 for p in parts)
    for n,row in enumerate(rows+doc['cal']):
        ids=tok.encode(row['text']).ids
        assert ids==row['ids']
        if n>=len(rows):continue
        f=n//2%32;q=panel[n//64]
        assert row['text']==frame(f,q['words'][n%2],q['ref'])
        assert len(ids)==len(rows[0]['ids']) and ids[-10:]==rows[0]['ids'][-10:]
        assert len(ids)-11-row['lo']==14+8*((f>>3&1)-(f>>2&1))
        assert rows[n^2]['chosen']!=row['chosen'] and rows[n^8]['chosen']==row['chosen']
        assert rows[n^8]['ids'][-14:]==ids[-14:]
        assert row['ids'][row['lo']:row['hi']]==tok.encode(' '+row['word'],add_special_tokens=False).ids
    a=dict(np.load(path/'arms.npz'))
    assert all(np.isfinite(v).all()for v in a.values())
    assert max(read(path/'audit.json')['errors'].values())<.005
    ix=a['rec'];assert np.array_equal(ix,np.arange(2048,4096,2))
    assert np.max(abs(a['base'][ix]-a['replay']))<.005
    stat=read(R/f'{tag}_stats.json')
    for cell,s in stat.items():
        if cell=='effects':continue
        m=(ix>=0 if cell=='all' else (ix//32%2==int(cell)if len(cell)==1 else ix//8%8==int(cell,2)))
        i=ix[m]
        x=gaps(a['base'][i]);t=gaps(a['base'][i^2])
        v={k:gaps(a[k][m]) for k in s['p']}
        d=t-x
        for k,z in v.items():eq(((z-x)*d).sum()/norm(d),s['p'][k][0])
        eq(1-norm(v['flip6']-t)/norm(d),s['flip6'][0])
        for typ,target,arm in [('keep',x,'keep6'),('turn',t,'turn6'),('other',gaps(a['base'][i^1]),'otherSix')]:
            err=norm(v[typ+'Pair']-target);den=norm(v[arm]-target)
            eq(1-err/den,s[typ]['gainVsSix'][0])
            if typ!='other':eq((norm(v[typ+'Wrong']-target)-err)/den,s[typ]['vsWrong'][0])
        for k in s['rescue']:eq(1-norm(v[k]-x)/norm(v['mid']-x),s['rescue'][k][0])
    src=np.array([k for k in range(2048,4096) if rows[k]['chosen']])
    dst=src^2;data=np.load(path/'inputs.npz')
    assert np.array_equal(data['ix'],np.r_[np.arange(2048),src])
    assert not np.any(np.isin(dst,data['ix']))
    vx=gaps(a['donor'][src])-gaps(a['base'][src])
    vy=gaps(a['donor'][dst])-gaps(a['base'][dst])
    pred=dict(np.load(path/'pred.npz'));assert np.abs(vx-gaps(pred['source'])).max()<.005
    pre=read(R/f'{tag}_forecast.json')['all']
    for k,z in pred.items():
        if k=='source':continue
        eq(1-norm(vy-gaps(z))/norm(vy),pre[k]['R'][0])
    assert len([json.loads(v)for v in (R/f'{tag}_cases.jsonl').read_text('utf8').splitlines()])==1024
    print(tag,'PASS 4096+192 inputs, 1024 crossed, 1024 unseen, lock',lock['at'],read(path/'audit.json')['errors'])
if __name__=='__main__':
    old.verify(R/'seal.json')
    if (R/'final.json').exists():old.verify(R/'final.json')
    for tag in sys.argv[1:]or MODELS:audit(tag)
