"""From original arms, compare 55-pair arithmetic against centered eleven-color estimates."""
from p4701_panel import *
import json
l,h=np.triu_indices(11,1)
def gaps(v):
    v=v.astype('float64')
    return v[...,l]-v[...,h]
def eq(a,b):np.testing.assert_allclose(a,b,atol=2e-8,rtol=2e-7)
def power(a):return np.vdot(a,a)
def run(tag):
    root=R/tag[0]
    assert read(root/'plan.json')['seal']==sha(R/'seal.json')
    for k,d in read(root/'done.json').items():assert sha(root/k)==d
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    doc=read(R/f'{tag}.json')
    rows=doc['rows'];panel=read(R/'groups.json')
    assert len(panel)==40 and len({u for q in panel for u in [*q['words'],q['ref']]})==200
    assert all(tok.encode(r['text']).ids==r['ids'] for r in rows+doc['cal'])
    for q in panel:
        assert len(set(sum([tok.encode(' '+u,add_special_tokens=False).ids for u in q['words']+[q['ref']]],[])))==10
    for i,r in enumerate(rows):
        g=panel[i//64];f=(i//4)%16
        assert r['text']==prompt(f>>3,(f>>2)&1,(f>>1)&1,f&1,g['words'][i%4],g['ref'])
        assert r['ids'][-10:]==rows[0]['ids'][-10:] and len(r['ids'])==len(rows[0]['ids'])
        assert r['ids'][r['lo']:r['hi']]==tok.encode(' '+r['word'],add_special_tokens=False).ids
        assert rows[i^4]['chosen']!=r['chosen'] and rows[i^12]['chosen']==r['chosen']
    a=dict(np.load(root/'arms.npz'))
    assert all(np.isfinite(v).all()for v in a.values())
    ix=a['rec']
    assert np.array_equal(ix,[i for i in range(2560) if i%4<2])
    assert abs(a['restoreBoth']-a['base'][ix]).max()<.005
    stat=read(R/f'{tag}_stats.json')
    for cell,val in stat.items():
        mask=(ix>=0)if cell=='all' else (ix//16%4==int(cell))
        j=ix[mask];x=gaps(a['base'][j]);d=gaps(a['base'][j^4])-x
        d0=gaps(a['neutral'][mask])-x
        for k in val['p']:
            y=gaps(a[k][mask])-x
            eq(np.vdot(y,d)/power(d),val['p'][k][0])
            eq(1-power(y-d)/power(d),val['R'][k][0])
            if k in val['rescue']:eq(1-power(y)/power(d0),val['rescue'][k][0])
        tally=[0,0,0]
        for z in j:
            u,v=[int(a['cal'][z//64*5+m].argmax())for m in (z%4,4)]
            if u==v:continue
            if not rows[z]['chosen']:u,v=v,u
            seen=int(a['base'][z].argmax())
            tally[0]+=1;tally[1]+=int(seen==u);tally[2]+=int(seen==v)
        assert tally==[val['gate']['all'][k]for k in ['n','hit','miss']]
    reg=read(R/f'{tag}_gain.json');pred=np.load(R/f'{tag}_gain.npz')
    d=(gaps(a['donors'])-gaps(a['base'])[:,None]).reshape(40,16,4,3,55)
    f=[i for i in range(16) if i%4 in (0,3)]
    x=d[:,f]
    for key,b in zip(('focus','same','order','relation'),(1,3,4,8)):
        y=d[:,[i^b for i in f]];z=np.empty_like(y)
        for i in range(3):
            v=np.delete(x,i,axis=3);t=np.delete(y,i,axis=3)
            scale=np.sum(v*t,(-2,-1))/np.sum(v*v,(-2,-1))
            z[:,:,:,i,:]=x[:,:,:,i,:]*scale[...,None]
        eq(z,gaps(pred[key+'_pred']))
        eq(1-power(z-y)/power(y),reg[key]['two']['R'][0])
    lock=read(R/'old_gain_lock.json')
    assert lock['protocol']==sha(R/'diagnostic.md') and lock['values'][tag]['oldSource']==sha(R/f'{tag}_old_gain.npz')
    assert len([json.loads(s)for s in (R/f'{tag}_cases.jsonl').read_text('utf8').splitlines()])==2560
    print(tag,'PASS',read(root/'audit.json')['errors'],len(rows),len(ix),len(f)*40*4*3)
if __name__=='__main__':
    old.verify(R/'seal.json')
    if (R/'final.json').exists():old.verify(R/'final.json')
    for tag in sys.argv[1:]or MODELS:run(tag)
