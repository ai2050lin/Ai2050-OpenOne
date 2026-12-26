from p4632_align import *
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
@t.no_grad()
def run():
    f=read(D/'freeze.json');data=read(D/'pool.json')
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    enc=lambda x:tok.encode(x).ids
    desc=[];rr=[]
    for tag in ['011','000']:
        for g,p in f['sets'][tag]['groups'].items():
            if not p['qualified']:continue
            a,b=p['qualified'][0]
            for form in range(2 if tag=='011' else 1):
                for i in [a,b]:
                    name=data[i]['names'][form]
                    text='Plant guide\n'+name+'\nTypical flower color:'
                    ids=enc(text)
                    assert ids==enc('Plant guide\n')+enc(name)+enc('\nTypical flower color:')
                    desc.append(dict(tag=tag,genus=g,i=i,form=form,name=name,text=text,ids=ids,truth=data[i]['gold']))
                    rr.append(ids)
    assert len(rr)==126
    x,last=engine.inputs(rr)
    for j in range(14):
        s.fwd(x,j,40)
        s.log('input B'+str(j),2+2*j)
    n=len(last)
    ref=x.clone()
    z=x.repeat(4,1,1);e=last.repeat(4)
    arm=t.arange(4,device=x.device).repeat_interleave(n)
    pos=t.arange(s.W,device=x.device)
    causal=pos[None,:]>pos[:,None]
    name=(pos[None,:]>=3)&(pos[None,:]<=e[:,None]-6)
    tail=pos[None,:]>e[:,None]-6
    for j in range(14,40):
        with s.layers(j)as ls:
            l=ls[0];m=l.self_attn
            for h in ref.split(32):h.copy_(s.block(l,h))
            for off in range(0,len(z),32):
                r=slice(off,off+32);u=z[r];b=l.input_layernorm(u)
                def qkv(w):return w(b).view(len(b),s.W,-1,m.head_dim)
                q=m.q_norm(qkv(m.q_proj)).transpose(1,2)
                k=m.k_norm(qkv(m.k_proj)).transpose(1,2)
                q,k=apply_rotary_pos_emb(q,k,*s.rot)
                v=qkv(m.v_proj).transpose(1,2).repeat_interleave(m.num_key_value_groups,1)
                w=(q@k.repeat_interleave(m.num_key_value_groups,1).transpose(-1,-2))*m.scaling
                edge=(tail[r,:,None]&name[r,None,:])[:,None]
                w=w.masked_fill(causal,-t.inf)
                w=w-edge*((arm[r]&1).float()[:,None,None,None]*np.log(2.))
                p=w.softmax(-1)
                # scale after the denominator for the value arm
                p=p*(1.-edge*((arm[r]&2).float()[:,None,None,None]*.25))
                u.add_(m.o_proj((p@v).transpose(1,2).reshape_as(u)))
                u.add_(l.mlp(l.post_attention_layernorm(u)))
        s.log('function B'+str(j),30+int((j-13)*2.6))
    y=s.score(z,e).view(4,n,-1)
    err=float((s.score(ref,last)-y[0]).abs().max())
    assert err<.002 and t.isfinite(y).all()
    print('replay',err)
    write(s.out/'meta.json',dict(rows=desc,err=err,freeze=sha(D/'freeze.json')))
    np.save(s.out/'y.npy',y.cpu().numpy())
def analyze():
    path=done32('function1')
    rr=read(path/'meta.json')['rows']
    y=np.load(path/'y.npy')[:,:,:11].transpose(1,0,2).astype(float)
    gold=np.array([r['truth']for r in rr])
    p=(y.argmax(-1)==gold[:,None])
    cy=y-y.mean(-1,keepdims=True)
    h=cy[:104].reshape(26,2,2,4,11)
    g=h[:,:,:,1:]-h[:,:,:,:1]
    vals={k:align(a)for k,a in [('natural',h[:,:,:,0]),('both',g),('odds',g[:,:,:,0]),('value',g[:,:,:,1]),('interaction',g[:,:,:,2]-g[:,:,:,0]-g[:,:,:,1])]}
    dif=np.array(vals['both']['diff'])-vals['natural']['diff']
    vals['gain']=ci(dif)
    vals['same_all']=p[:104].reshape(26,4,4).all(1).sum(0).tolist()
    vals['same_both']=p[:104].reshape(26,2,2,4).all(2).sum(0).tolist()
    vals['different_both']=p[104:].reshape(11,2,4).all(1).sum(0).tolist()
    ab=y[104:].reshape(11,2,4,11);gold=gold[104:].reshape(11,2)
    w=np.eye(11)[gold]
    e=((w[:,0]-w[:,1])[:,None,:]*(ab[:,0]-ab[:,1])).sum(-1)/2
    vals['different_S']=[ci(v)for v in e.T]
    vals['per_pair']=e.tolist()
    print([(k,v['gap'])for k,v in vals.items() if isinstance(v,dict)])
    print(vals['same_all'],vals['different_both'],vals['gain'],vals['different_S'])
    write(D/'function.json',vals)
if __name__=='__main__':
    if len(sys.argv)==1:analyze()
    else:launch32(run)
