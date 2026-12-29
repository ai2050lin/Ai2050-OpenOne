"""Per-case navigation, winner concentration, paired intervention ledger and numeric checks."""
from p4714_score import *
from p4714_disjoint import L
import json
def rows(tag,base):
    same=base==R
    folder=base/tag[0]
    y=dict(np.load(folder/'test.npz'))
    c=dict(np.load(folder/'control.npz'))
    val=read(base/f'{tag}_summary.json')
    d=read(base/f'{tag}.json')
    mult=24 if same else 8
    native=c['native']if same else y['000']
    preds=np.load(folder/'forecast.npz')['pred']
    assert preds.shape==(4,48,8,11,11)
    ns=mult*NT
    pairs=read(base/'groups.json')
    for k in range(ns+(NT*24 if same else 0)):
        bridge=k>=ns
        group=(k-ns)//24 if bridge else k//mult
        row=d['bridge'][k-ns] if bridge else d['main'][NF*mult+k]
        assert row['g']==group+NF and d['name'][k]['target']==row['target']
        z=c['bridge'][k-ns] if bridge else native[k]
        ix=group*8+k%8 if not bridge and k%mult<8 else None
        if ix is not None:assert np.array_equal(y['000'][ix],z)
        yield dict(model=tag,subset=base.name,group=group+NF,pair=pairs[group+NF]['names'],sourceRow=k-ns if bridge else NF*mult+k,source='bridge'if bridge else 'main',
                text=row['text'],ids=row['ids'],nameText=d['name'][k]['text'],nameScores=c['name'][k].tolist(),
                target=row['target'],nameChoice=int(c['name'][k].argmax()),scores=z.tolist(),first=colors[int(z.argmax())],
                singleRows=[group*4+i for i in range(4)],nameRow=k,interventionRow=ix,swap=ix^1 if ix is not None else None,
                peer=ix^8 if ix is not None else None,predIndex=[group,k%8]if ix is not None else None)
def detail(tag,base):
    f=base/tag[0]
    y=dict(np.load(f/'test.npz'))
    c=dict(np.load(f/'control.npz'))
    d=read(base/f'{tag}.json')
    x=y['000'].astype(float)
    s=read(base/f'{tag}_summary.json')
    n=24 if base==R else 8
    name=c['name'][:n*NT].reshape(NT,n,2)[:,:8].argmax(-1)
    pos=np.array([0,1,1,0,1,0,0,1])
    assert (name[:,:4]==pos[:4]).sum()==s['behavior']['test']['same']['nameHits']
    assert (name[:,4:]==pos[4:]).sum()==s['behavior']['test']['other']['nameHits']
    controls=c['single'].reshape(NT,2,2,11).argmax(-1)
    out={'winner':{},'ties':int((c['name'][:,0]==c['name'][:,1]).sum()),'sorted':[], 'damage':{}, 'polarity':{}}
    for k in arms:
        winners=y[k].argmax(-1)
        out['winner'][k]=dict(zip(colors,np.bincount(winners,minlength=11).tolist()))
        e=groupnorm(centered(y[k])-centered(x))
        out['damage'][k]=float(e.sum())
        if k in cells:
            changed=(winners!=x.argmax(-1))
            native=x[np.arange(len(x))^1].argmax(-1)
            out['polarity'][k]=dict(changed=int(changed.sum()),agreeAfterSwap=int(((winners==native)&(native!=x.argmax(-1))).sum()))
    out['naturalChanged']=int((x.argmax(-1)!=x[np.arange(len(x))^1].argmax(-1)).sum())
    for g in range(NT):
        i=g*8
        a=controls[g,:,0]
        u=x[i:i+8].argmax(-1)
        out['sorted'].append(dict(g=NF+g,stable=(NF+g)in s['behavior']['which'],twoColors=controls[g].tolist(),
            name=name[g].tolist(),tops=u.tolist(),netMatch=(u==a[pos]).astype(int).tolist(),netOther=(u==a[1-pos]).astype(int).tolist()))
    for rel,sl in [('same',slice(0,4)),('other',slice(4,8))]:
        p=[j for j in out['sorted'] if j['stable']]
        m,n0=[sum(sum(v[key][sl])for v in p)for key in ('netMatch','netOther')]
        assert [m,n0,len(p)*4-m-n0]==s['behavior']['test'][rel]['counts']
    h14=np.load(f/'forecast.npz')['pred'][-1]
    out['relativeError']={}
    for j,(k,v) in enumerate(effects(y).items()):
        t=v.reshape(NT,8,11);u=h14[:,:,j]
        t=t-t.mean(0);u=u-u.mean(0)
        errors=float(((t-u)**2).sum());ref=float((t*t).sum())
        assert abs(1-errors/ref-s['predict'][k]['h14']['R'][0])<1e-8
        out['relativeError'][k]=dict(sse=errors,sst=ref)
    write(base/f'{tag}_detail.json',out)
    print(base.name,tag,'winners',max(out['winner']['000'].items(),key=lambda t:t[1]),'natural switched',out['naturalChanged'],'ties',out['ties'])
def tables(base):
    total=0
    with (base/'case_results.jsonl').open('w',encoding='utf8')as stream:
        for tag in MODELS:
            detail(tag,base)
            for row in rows(tag,base):
                stream.write(json.dumps(row,ensure_ascii=False)+'\n');total+=1
    assert total==3*NT*(48 if base==R else 8)
if __name__=='__main__':
    check_write(R,1<<28)
    for base in (R,L):
        if all((base/(tag+'_summary.json')).exists()for tag in MODELS):tables(base)
