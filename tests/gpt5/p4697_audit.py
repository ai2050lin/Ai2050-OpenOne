"""Local independent arithmetic from 11 scores. No regressors or model executed here."""
from p4697_panel import *
from pathlib import Path
from PIL import Image
def mae(v):
    a,b=np.triu_indices(11,1)
    return np.abs(v[...,a]-v[...,b]).mean()
def near(a,b):assert abs(a-b)<1e-7,(a,b)
def validate(tag,last):
    f=R/tag[0]
    doc=read(R/f'{tag}.json')
    rows=doc['rows']
    canonical=read(R/'qwen.json')
    assert [r['text'] for r in rows]==[r['text']for r in canonical['rows']]
    assert len(set(r['text']for r in rows))==848
    assert doc['model']==describe(tag)
    assert len(set(sum(doc['colors'],[])))==48
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    for base in range(0,len(rows),4):
        seen=set()
        for row in rows[base:base+4]:
            ids=row['ids'][row['lo']:row['hi']]
            assert seen.isdisjoint(ids)
            assert tok.decode(ids).strip()==row['word']
            assert row['ids']==tok.encode(row['text']).ids
            seen.update(ids)
    assert doc['edges']==[[a,b]for a in range(848)for b in range(a//4*4,a//4*4+4)if b!=a]
    for file in ['done.json','sealed.json']:
        values=read(f/file)
        for k,v in values.get('hashes',values).items():assert sha(f/k)==v
    plan=read(f/'plan.json')
    assert plan['seal']==sha(R/'seal.json') and plan['offline']
    log=(f/'progress.log').read_text()
    assert last<log[:19] and 'complete 100/100' in log
    assert log.index(' B13 ')<log.index(' locked ')<log.index(' B14 ')
    assert (f/'sealed.json').stat().st_mtime<(f/'arms.npz').stat().st_mtime
    assert max(read(f/'audit.json')['errors'].values())<.005
    z=np.load(f/'arms.npz');p=np.load(f/'blind.npz')
    assert all(np.isfinite(v).all() for file in [z,p]for v in file.values())
    a,b=np.triu_indices(11,1)
    for k in p.files:
        if not k.endswith('_55'):assert np.allclose(p[k][:,a]-p[k][:,b],p[k+'_55'])
    i,j=np.array(doc['edges']).T
    def centered(x):return x.astype(float)-x.mean(1,keepdims=True,dtype=float)
    natural=centered(z['base'])
    u=centered(z['dynamic'])
    score=read(R/f'{tag}_stats.json')
    for name,value in score['natural'].items():
        near(mae(natural-p[name]),value['mae'][0])
        assert (natural.argmax(1)==p[name].argmax(1)).sum()==value['correct']
    # For an incomplete 4x4 design the marginals contain -1/3 of the opposite main effect.
    m=u.reshape(-1,12,11).mean(1).repeat(4,0)
    r=u.reshape(-1,3,11).mean(1)-m
    d=u[np.argsort(j)].reshape(-1,3,11).mean(1)-m
    r,d=(9*r+3*d)/8,(9*d+3*r)/8
    for key,x in zip(['M','R','D'],[m,r,d]):near(mae(p[key]-x),score['main'][key]['mae'][0])
    near(mae(p['add']-m[i]-r[i]-d[j]),score['main']['add']['mae'][0])
    assert np.allclose(p['add'],p['M'][i]+p['R'][i]+p['D'][j])
    assert np.allclose(p['joint']-p['add'],np.load(f/'forecast.npz')['interaction'])
    si,sj,final=natural[i].argmax(1),natural[j].argmax(1),u.argmax(1)
    pi,pj=p['natural'][i].argmax(1),p['natural'][j].argmax(1)
    vals=np.sort(natural[j],axis=1)
    third=(si!=sj)&(si!=final)&(sj!=final)
    for label,mask in [('low',vals[:,-1]-vals[:,-2]<=1),('all',i>=0)]:
        for name in ['joint','add','donor','oldJoint']:
            pred=p[name].argmax(1)
            guess=(pi!=pj)&(pi!=pred)&(pj!=pred)
            correct=(pi==si)&(pred==final)
            s=score[label][name]
            for key,event in [('changes',si!=final),('strict',(si!=final)&correct),('thirdTP',third&guess),('thirdFP',~third&guess),('thirdExact',third&correct&(pj==sj)),('third',third)]:
                assert (mask&event).sum()==s[key]
    # score the same projection in all pairwise margins instead of centered scores.
    def pairs(x):
        x=x.astype(float)
        return x[:,a]-x[:,b]
    delta=pairs(u)-pairs(natural[i])
    seen=(i//8%3==0)&(i%8<4)
    hold=(i//8%3!=0)&(i%8>=4)
    assert not set(i[seen]//8)&set(i[hold]//8)
    pick=read(R/f'{tag}_choice.json')
    assert pick['data']==sha(f/'arms.npz')
    for w,meta in score['test'].items():
        def rec(mask):return 1-(np.square(pairs(z[w])[mask]-pairs(u)[mask]).sum()/np.square(delta[mask]).sum())
        near(rec(hold),meta['recovery'][0])
        if w.startswith('end'):
            near(rec(seen),pick['discovery'][w])
            v=(pairs(z[w+'plus'])-pairs(z[w+'wrong']))[hold]
            near((delta[hold]*v).sum()/np.square(delta[hold]).sum(),meta['specific'][0])
    assert max(pick['discovery'],key=pick['discovery'].get)==pick['selection']
    paired=read(R/f'{tag}_paired.json')
    for key in pick['discovery']:
        near(paired[key]['held'][1],score['test'][key]['recovery'][0])
        near(paired[key]['discovery'][0],pick['discovery'][key])
    near(sum(row['projected'][0]for row in read(R/f'{tag}_error.json')['error'].values()),1)
    print(tag,log[:19],read(f/'sealed.json')['time'],log.splitlines()[-1][:19],read(f/'audit.json')['errors'])
    return log.splitlines()[-1][:19]
def audit():
    old.verify(R/'seal.json')
    names={r['word']for r in read(R/'qwen.json')['rows']}
    assert len(names)==424
    for f in [history/'qwen.json',prev/'qwen.json',train/'qwen.json',prior/'qwen_known.json',prior/'qwen_new.json']:
        a=read(f)
        assert not names.intersection(r['word']for r in (a['rows'] if type(a)==dict else a))
    last=''
    for tag in MODELS:last=validate(tag,last)
    for name in ['example','boundary','depth','roles','winner','paired']:
        with Image.open(R/f'{name}.png')as image:image.verify()
    seal=R/'final.json'
    if '--seal'in sys.argv:
        assert not seal.exists() and (R/'README.md').exists()
        files=sorted([p for p in R.rglob('*')if p.is_file()]+list(Path(__file__).parent.glob('p4697_*.py')))
        write(seal,dict(phase=4697,n=len(files),time=time.strftime('%F %T'),size=sum(f.stat().st_size for f in files),offline=True,files={f.relative_to(ROOT).as_posix():sha(f)for f in files}))
    if seal.exists():
        data=read(seal)
        for k,v in data['files'].items():assert sha(ROOT/k)==v
        print(data['n'],data['size'],sha(seal))
if __name__=='__main__':audit()
