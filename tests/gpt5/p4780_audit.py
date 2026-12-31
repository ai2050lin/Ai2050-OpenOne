"""CPU audit of source masks, projected writes, exact donations and answer scores."""
from p4780_panel import *
import json,csv,struct
run='P4780/'+sha(R/'seal.json')[:16]
rows=read(R/'rows.json');doc=read(R/'llama.json');spec=read(M/'arms.json')
arms=list(spec);j=arms.index
N=len(rows);a=np.arange(N)
slot,mode,topic,demo,style=[np.array([r[k] for r in rows])for k in ['slot','mode','topic','demo','style']]
idx=np.array([words.index(r['answer'])for r in rows]);tokens=np.array(doc['cols'])[:,0]
sources={'full':'HDF','omit':'HD','once':'H','natural':'H'}
rank={h:np.array([r[h]if r[h]!=None else -1 for r in rows])^(idx%2)for h in 'HDF'}
heads={'8':(15,1),'24':(17,2),'27':(17,4)}
def part(i):return M/f'part{i}.npz'
def delta(x,y,lim=.001):
    v=float(np.max(abs(x-y)));assert v<lim,(v,lim)
    return v
def bf16(name):
    root=MODELS['llama'];paths=read(root/'model.safetensors.index.json')['weight_map']
    p=root/paths[name]
    with p.open('rb')as f:
        size=struct.unpack('<Q',f.read(8))[0];entry=json.loads(f.read(size))[name]
    assert entry['dtype']=='BF16'
    return np.memmap(p,mode='r',offset=8+size+entry['data_offsets'][0],dtype='<u2',shape=tuple(entry['shape']))
def val(x):return np.left_shift(x.astype('<u4'),16).view('<f4').astype(float)
def basis():
    w=val(bf16('model.layers.18.mlp.up_proj.weight')[10857])*val(bf16('model.layers.18.post_attention_layernorm.weight'))
    return {k:w@val(bf16(f'model.layers.{l}.self_attn.o_proj.weight')[:,int(k)*128:int(k)*128+128])for k,(l,b)in heads.items()}
def audit(start,vec):
    p=np.load(part(start));ii=a[start:start+256]
    for k in p.files:assert np.isfinite(p[k]).all(),k
    o=p['option'];assert np.all(p['logits'][:,:,0]>=o.max(-1)-.00001)
    for b in range(4):
        x,y=np.where(p['ids'][:,:,0]==tokens[b])
        if len(x):delta(p['logits'][x,y,0],o[x,y,b],.00001)
    bad=np.where((p['ids'][:,:2,0]!=p['orig_ids'][:,0,None]).any(1))[0];assert np.array_equal(bad,p['bad'])
    re=delta(o[:,:2],p['orig_option'][:,None],.03)
    g=p['gate'];u=p['up'];s=g/(1+np.exp(-g));z=p['before'];ap=p['applied']
    prod=delta(s*u,z,.002);delta(z[0],p['origZ'],.002)
    for b,k in enumerate(arms):
        f=spec[k].get('fix')
        expect=z[b]
        if f:
            delta(z[b],z[j('head7' if k=='headGU'else'all')])
            if f=='GU':expect=p['origZ']
            if f=='U':expect=s[b]*u[0]
            if f=='G':expect=s[0]*u[b]
            if f=='opposite':expect=p['origZ'][np.arange(256)^1]
        delta(ap[b],expect)
    delta(abs(p['peer'][0]),p['ratio']*abs(p['origZ']-z[j('fixpeer')]))
    res={}
    for h,(l,bit)in heads.items():
        mass=p['mass'+h];proj=p['project'+h];act=p['applied'+h]
        assert float(p['replay'+h].max())<.001
        delta(mass.sum(-1),1,.0001)
        q=p['attention'+h][0];width=q.shape[-1]
        reg=np.array([x+[0]*(width-len(x))for x in doc['reg'][start:start+256]])
        delta(np.stack([(q*(reg==k)).sum(-1)for k in range(8)],-1),mass[0],.0001)
        amp=p['amp'+h];assert np.allclose(amp[:,:,0],amp[:,:,1],atol=.001,rtol=.001)
        diff=delta(p['term'+h][0]@vec[h],proj[0],.0001)
        for b,(k,op) in enumerate(spec.items()):
            if op.get('equal'):continue
            keep=list(range(8))
            if op.get('bits',0)&bit:keep=[v for v in keep if v not in op['parts']]
            y=proj[b][:,keep].sum(-1)
            if op.get('drop'):y/=mass[b][:,keep].sum(-1)
            delta(y,act[b])
        res[h]=dict(projection=diff,replay=float(p['replay'+h].max()),match=float(abs(amp[:,:,0]-amp[:,:,1]).max()))
    return dict(start=start,bad=ii[bad].tolist(),replay=re,product=prod,heads=res)
def main():
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
    for f,h in read(M/'done.json').items():assert sha(M/f)==h
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    for i,r in enumerate(rows):
        assert tk.encode(r['text']).ids==doc['seq'][i]
        assert idx[i]==(idx[i^1]^1)
        for h in sources[style[i]]:
            jump=2**(len(sources[style[i]])-sources[style[i]].index(h))
            q=i^jump
            assert idx[q]==idx[i]and rank[h][q]!=rank[h][i]
            tags=np.array(doc['reg'][i])
            assert doc['reg'][q]==doc['reg'][i]and tags[-1]==7
            diff=tags[np.array(doc['seq'][q])!=np.array(doc['seq'][i])]
            assert set(diff)=={'HDF'.index(h)+1}
            text=tk.decode(np.array(doc['seq'][i])[tags=='HDF'.index(h)+1].tolist())
            assert text.strip().split(' | ')[rank[h][i]].startswith(r['answer']+' = '+['sports','weather'][r['topic']])
    vec=basis()
    checks=[audit(i,vec)for i in range(0,N,256)]
    out=dict(run=run,checks=checks,excludedSlots=sorted({q//32 for b in checks for q in b['bad']}))
    print('audit',len(checks),out['excludedSlots']);write(R/'audit.json',out)
if __name__=='__main__':main()
