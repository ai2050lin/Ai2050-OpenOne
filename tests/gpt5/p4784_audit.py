"""Reconstruct masks, token identities and causal deltas from the original raw partitions."""
from p4784_gate import *
import json,struct
from functools import lru_cache
rows=read(R/'rows.json');doc=read(R/'llama.json')
run='P4784/'+sha(R/'seal.json')[:16];tok=np.array(doc['cols'])[:,0]
a=np.arange(len(rows));idx=np.array([words.index(x['answer'])for x in rows])
slot,mode,topic,dual,policy,examples,group,who,pat,alt=[np.array([r[k]for r in rows])for k in ['slot','mode','topic','dual','policy','examples','group','speaker','pattern','alt']]
def err(u,v,b=.001):
    e=float(np.abs(u-v).max());assert e<b,(e,b);return e
def gram(l,h):
    root=MODELS['llama'];key=f'model.layers.{l}.self_attn.o_proj.weight'
    f=root/read(root/'model.safetensors.index.json')['weight_map'][key]
    with f.open('rb')as q:
        n=struct.unpack('<Q',q.read(8))[0];entry=json.loads(q.read(n))[key]
    assert entry['dtype']=='BF16'
    a=np.memmap(f,mode='r',offset=8+n+entry['data_offsets'][0],dtype='<u2',shape=tuple(entry['shape']))
    w=np.left_shift(a[:,128*h:128*h+128].astype('<u4'),16).view('<f4').astype(float)
    return w.T@w
def checkScores(v):
    for k in v.keys():assert np.isfinite(v[k]).all(),k
    assert (v['logits'][...,0]>=v['option'].max(-1)-.0001).all()
    for i,t in enumerate(tok):
        mask=v['ids'][...,0]==t
        if mask.any():err(v['logits'][...,0][mask],v['option'][...,i][mask],.0001)
def trial(p,ref,arms,unit,G):
    checkScores(p)
    j=arms.index;n=len(p['index']);r=np.arange(n);rid=p['index']
    assert np.all(np.diff(rid.reshape(-1,unit),axis=1)>0)
    assert (slot[rid]==slot[rid[r^(unit//2)]]).all()
    assert (idx[rid]==idx[rid[r^(unit//2)]]).all()
    assert (idx[rid]^1==idx[rid[r^1]]).all()
    re=err(p['option'][:,:2],ref['option'][rid,None],.03)
    orig=err(p['orig_option'],ref['option'][rid],.03)
    back=err(p['option'][:,[j('restore8'),j('restorePair')]],p['option'][:,0:1],.03)
    bad=rid[(p['ids'][:,:2,0]!=ref['ids'][rid,0,None]).any(1)|(p['orig_ids'][:,0]!=ref['ids'][rid,0])]
    assert np.array_equal(p['bad'],bad)
    prod=err(p['product'],p['gate']/(1+np.exp(-p['gate']))*p['up'],.002)
    match=[];delta=[];replay=[]
    op=r^1;partner=r^(unit//2);rule=r^2 if unit==8 else op
    for tag in ['8','24','27']:
        base=p['raw'+tag].astype(float);y=p['actual'+tag].astype(float)
        terms=p['term'+tag].astype(float);q=terms[0];b=j('off8');dam=terms[b]
        amp=p['amp'+tag];match.append(err(amp[...,0],amp[...,1]))
        replay.append(float(p['replay'+tag].max()));assert replay[-1]<.001
        def norm(z):return np.sqrt(np.maximum(0,((z@G[tag])*z).sum(-1,keepdims=True)))
        def rot(z):
            u=np.roll(z,37,-1);return u*norm(z)/np.maximum(norm(u),1e-12)
        if tag=='8':
            v=p['cue'][0].astype(float);w=p['alpha'][0].astype(float)
            avg=lambda v0:np.einsum('nt,ntd->nd',w,v0)
            delta.append(err(avg(v),q))
        for h,k in enumerate(arms):
            t=base[h].copy()
            if tag=='8':
                delta.append(err(base[0],t))
                if k.startswith('lock')or k=='off8':t-=q
                if k=='rot8':t-=rot(q)
                for name,s in [('opposite8',op),('partner8',partner),('rule8',rule)]:
                    if k==name:t+=avg(v[s]-v)
            else:
                if k.startswith('lock'):delta.append(err(base[h],base[b]))
                if k in ['off'+tag,'offPair']:t-=q
                if k=='rotPair':t-=rot(q)
                for name,s in [('swap'+tag,rule),('swapPair',rule),('samePair',rule^1),('wrongPair',op),('partnerPair',partner),('partnerWrong',partner^1)]:
                    if k==name:t+=q[s]-q
                if k=='partnerRot':t+=rot(q[partner])-q
                for name,s in [('lock'+tag,r),('lockPair',r),('lockWrong',op),('lockRule',rule)]:
                    if k==name:t+=q[s]-dam
                if k=='lockRot':t+=rot(q-dam)
            delta.append(err(t,y[h]))
    return dict(n=n,bad=bad.tolist(),logits=re,original=orig,restore=back,head=max(replay),branch=max(delta),norm=max(match),product=prod)
def files():return sorted(C.glob('u*.npz'))
def audit():
    for k,h in read(R/'seal.json').items():assert sha(ROOT/k)==h
    plan=read(R/'selection.json');ref=original();checkScores(ref)
    assert plan==gate()
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    for i,v in enumerate(rows):
        assert tk.encode(v['text']).ids==doc['seq'][i]
        if v['examples']:
            labs=np.array(doc['seq'][i])[np.array(doc['reg'][i])==1]
            assert labs[topic[i]^v['order']]==tok[idx[i]]
            assert np.array_equal(np.array(doc['seq'][i])[np.array(doc['reg'][i])==6],labs[np.array(v['series'])^v['order']])
    checks=[];seen=[]
    if plan['rows']:
        for k,h in read(C/'done.json').items():assert sha(C/k)==h
        for k,h in read(R/'causal_seal.json').items():assert sha(ROOT/k)==h
        assert read(R/'causal_pre.json')[str((src/'p4784_causal.py').relative_to(ROOT))]==sha(src/'p4784_causal.py')
        G={str(h):gram(l,h)for l,h in [(15,8),(17,24),(17,27)]}
        for f in files():
            p=dict(np.load(f));seen+=p['index'].tolist()
            checks.append(trial(p,ref,read(C/'arms.json'),int(f.name[1]),G))
    assert seen==plan['rows']
    excluded=sorted(set(int(slot[i])for s in checks for i in s['bad']))
    write(R/'audit.json',dict(run=run,checks=checks,excluded=excluded))
    print(run,len(seen),'isolated',excluded)
if __name__=='__main__':audit()
