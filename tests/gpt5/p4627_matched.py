from p4627_cause import *
def panel27(d):
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    rows=[]
    for i,r in enumerate(d['pairs'][2:40],2):
        for form in range(2):
            for near in (0,1):
                for word in ('flower','leaf','blossom','foliage'):
                    a='Target: '+word+' color\n'
                    b='Record: plant profile\n'
                    prefix='Guide\n'+(b+a if near else a+b)+'Name\n'
                    assert len(tok.encode(prefix).ids)==14
                    for j,obj in enumerate(r['objects']):
                        name=obj['names'][form]
                        text=prefix+name+'\nAnswer:'
                        ids=tok.encode(text).ids
                        assert len(ids)==len(tok.encode(name).ids)+17
                        rows.append(dict(text=text,ids=ids,group=i,side=j,form=form,near=near,word=word,at=4+near*5))
    for k in range(0,len(rows),8):
        for v in (0,1):
            assert (np.ptp(np.array([r['ids']for r in rows[k+v:k+8:2]]),axis=0)>0).sum()==1
    return rows
@t.no_grad()
def run(d):
    rows=panel27(d);write(s.out/'rows.json',rows)
    x,last=engine.inputs([r['ids']for r in rows]+[[0]*28]);x=x[:-1];last=last[:-1]
    cue=t.tensor([r['at']for r in rows],device='cuda')
    j=t.arange(s.W,device='cuda')
    mask=(j>=14)&(j<=last[:,None]-3)
    route=[];entries={};writes=[];err=[]
    def diff(x):
        y=(x*mask[:,:,None]).view(38,2,2,4,2,-1)
        return y[:,:,:,:,0]-y[:,:,:,:,1]
    for i in range(40):
        if i in (0,8,14):entries[i]=diff(x).cpu()
        with s.layers(i)as ls:
            l=ls[0];m=l.self_attn;probs=[]
            if 8<=i<14:a0=t.empty_like(x);b0=t.empty_like(x)
            for st in range(0,len(x),32):
                idx=slice(st,st+32);u=x[idx]
                h=l.input_layernorm(u)
                shape=(*h.shape[:2],-1,m.head_dim)
                q=m.q_norm(m.q_proj(h).view(shape)).transpose(1,2)
                k=m.k_norm(m.k_proj(h).view(shape)).transpose(1,2)
                q,k=apply_rotary_pos_emb(q,k,*s.rot)
                scores=(q@k.repeat_interleave(m.num_key_value_groups,1).transpose(2,3))*m.scaling
                p0=scores.masked_fill(j[None,:]>j[:,None],-t.inf).softmax(-1)
                sel=mask[idx];row=t.arange(len(u),device='cuda')
                c=(p0.permute(0,3,1,2)[row,cue[idx]]*sel[:,None]).sum(-1)/sel.sum(1,keepdim=True)
                a=(p0.transpose(1,2)[row,last[idx]]*sel[:,None]).sum(-1)
                probs.append(t.stack([c,a],1))
                if 8<=i<14:
                    att=m(h,position_embeddings=s.rot,attention_mask=None)[0]
                    ff=l.mlp(l.post_attention_layernorm(u+att))
                    if not st:err.append(float((u+att+ff-s.block(l,u)).abs().max()))
                    a0[idx]=att;b0[idx]=ff;u.add_(att).add_(ff)
                else:u.copy_(s.block(l,u))
        if 8<=i<14:
            v=t.stack([diff(a0),diff(b0)])
            writes.append((v[:,:,:,:,0]-v[:,:,:,:,1]).cpu());del a0,b0,v
        route.append(t.cat(probs).cpu().numpy())
        s.log('cue B'+str(i),2+i*2)
    y=s.score(x,last).cpu().numpy()
    assert max(err)<.002 and np.isfinite(y).all()
    z=(entries[14]-entries[8]).numpy()
    w=t.stack(writes);total=t.from_numpy(z[:,:,:,0]-z[:,:,:,1])
    share=((w*total).sum(-1)/total.square().sum(-1)).numpy()
    assert abs(share.sum((0,1))-1).max()<.001
    np.savez(s.out/'check.npz',delta=z,share=share,route=np.stack(route),scores=y)
    write(s.out/'audit.json',dict(err=err,plan=sha(U/'matched.md')))
if __name__=='__main__':start27(run)
