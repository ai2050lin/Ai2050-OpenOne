"""CPU audit of source masks, projected writes, exact donations and answer scores."""
from p4782_panel import *
import json,csv,struct
run='P4782/'+sha(R/'seal.json')[:16]
rows=read(R/'rows.json');doc=read(R/'llama.json');spec=read(M/'arms.json')
arms=list(spec);j=arms.index
N=len(rows);a=np.arange(N)
slot,mode,topic,form,examples=[np.array([r[k] for r in rows])for k in ['slot','mode','topic','form','examples']]
idx=np.array([words.index(r['answer'])for r in rows]);tokens=np.array(doc['cols'])[:,0]
fmt=(a%8)//2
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
    for b in range(8):
        x,y=np.where(p['ids'][:,:,0]==tokens[b])
        if len(x):delta(p['logits'][x,y,0],o[x,y,b],.00001)
    bad=np.where((p['ids'][:,:2,0]!=p['orig_ids'][:,0,None]).any(1))[0];assert np.array_equal(bad,p['bad'])
    re=delta(o[:,:2],p['orig_option'][:,None],.03)
    g=p['gate'];u=p['up'];s=g/(1+np.exp(-g));z=p['before'];ap=p['applied']
    prod=delta(s*u,z,.002);delta(z[0],p['origZ'],.002)
    r=np.arange(256)
    delta(ap[j('fix')],p['origZ']);delta(ap[j('opposite')],p['origZ'][r^1])
    for k in ['fix','opposite','peer']:delta(z[j(k)],z[j('off')])
    delta(abs(p['peer'][0]),abs(p['origZ']-z[j('peer')])*p['ratio'])
    rr=delta(o[:,j('restore')],o[:,0],.03)
    v=p['cueV'];w=p['cueAtt'][0];adds=p['adds'];inv=p['inv']
    rebuild=delta(adds.sum(1)*inv,v)
    ah=delta(adds[:,1::2]@vec['8'],p['heads'].sum(-1))
    a8=p['act8'];e8=p['term8']
    delta(a8[j('off')],a8[0]-e8[0]);delta(a8[j('restore')],a8[0])
    delta((w[:,None]@v).squeeze(1),e8[0])
    for key,bit in [('rule',2),('topic',1),('both',3),('role',8),('family',4)]:
        diff=(w[:,None]@(v[r^bit]-v)).squeeze(1)
        delta(a8[j(key)]-a8[0],diff)
        if bit<3:
            x=(adds[r^bit]-adds)*inv[:,None]
            ary=[x[:,0],x[:,1:17:2].sum(1),x[:,2:17:2].sum(1),x[:,17::2].sum(1),x[:,18::2].sum(1),
                 adds[r^bit].sum(1)*(inv[r^bit]-inv)]
            for nm,val in zip(['E','A0','M0','A8','M8','scale'],ary):
                delta(a8[j(key+nm)]-a8[0],(w[:,None]@val).squeeze(1))
            delta(sum(ary),v[r^bit]-v)
    hd={}
    for h,(l,bit)in heads.items():
        t0=p['term'+h];y=p['act'+h];b=j('off')
        err=delta(t0@vec[h],p['axis'+h],.0001)
        amp=p['amp'+h];assert np.allclose(amp[:,:,0],amp[:,:,1],atol=.001,rtol=.001)
        if h!='8':
            if start>=1024:delta(t0,0)
            for k,q in spec.items():
                if not q.get('action'):continue
                t=j(k);p0=0 if q['action']in ['erase','cross','sameOutput']else b
                delta(a8[t],a8[p0]);delta(t0[t],t0[p0])
                if not(q['bits']&(bit//2)):delta(y[t],y[p0]);continue
                if q['action']=='dynRot':continue
                v0={'erase':0,'lock':t0[0],'wrong':t0[0,r^1],'cross':t0[0,r^2],
                  'otherRule':t0[0,r^2],'sameOutput':t0[0,r^3]}[q['action']]
                delta(y[t],y[p0]-t0[p0]+v0)
        hd[h]=dict(axis=err,replay=float(p['replay'+h].max()),norm=float(abs(amp[:,:,0]-amp[:,:,1]).max()))
    return dict(start=start,ids=ii[bad].tolist(),replay=re,rescue=rr,product=prod,rebuild=rebuild,headSplit=ah,heads=hd)
def main():
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
    for f,h in read(M/'done.json').items():assert sha(M/f)==h
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    for i,r in enumerate(rows):
        assert tk.encode(r['text']).ids==doc['seq'][i]
        assert idx[i]==(idx[i^1]^1)
        assert r['text'].endswith('Answer:') and doc['reg'][i][-1]==7
        header=np.array(doc['seq'][i])[np.array(doc['reg'][i])==1]
        assert header[r['order']^topic[i]]==tokens[idx[i]]
        if fmt[i]>=2:assert idx[i^3]==idx[i]
    vec=basis();checks=[audit(k,vec)for k in range(0,N,256)]
    out=dict(run=run,checks=checks,excluded=sorted({int(slot[i])for b in checks for i in b['ids']}))
    write(R/'audit.json',out);print(run,'audited',len(checks),'excluded',out['excluded'])
if __name__=='__main__':main()
