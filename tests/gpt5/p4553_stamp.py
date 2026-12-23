"""Two-block diagnostic on three name forms: causal MLP response per isolated name."""
from p4553_base import *
from p4553_natural import packed,entry
from p4553_edge import probes,predict,product,residual,masked_output
def collect(p,d):
    docs=read(D/'natural/local/inputs.json');rows=docs['alone'];bank=roster53()['bank']
    t,old,log=entry(d)
    gen=np.array([v['genus']for v in bank]);indices=[np.flatnonzero(gen==a) for a in sorted(set(gen))]
    res={}
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        chunk,mask,rot=packed(t,net,old,rows)
        ar=t.arange(64,device='cuda')[None,:]
        for l in range(2):
            with net.block(l)as layer:
                sel=read(SRC52/f'native/local/B{l}.json')
                dev=probes(t,layer,sel['H'],{})
                H=t.zeros(40,dtype=t.bool,device='cuda');H[sel['H']]=True
                groups=defaultdict(list)
                for j,row in enumerate(chunk):
                    small,pos,_=row;x=pad(t,small)
                    ban=make(t,mask,pos)[0]['inCue']
                    q,k,v=net.qkv(layer,x,rot)
                    out=masked_output(t,layer,q,k,v,mask)
                    loc=(ii,pos[:,5])
                    r=residual(layer,x,out);g,u,a=product(layer,r)
                    top,_=predict(t,layer,dict(dev,start=pos[:,4]),q,k,v,loc,r[loc],g[loc],u[loc],a[loc],'jac')
                    oc=t.where(H[None,:,None,None],masked_output(t,layer,q,k,v,ban),out)
                    cut=residual(layer,x,oc);_,_,b=product(layer,cut)
                    diff=(b.float()-a.float())*dev['down'].sqrt()
                    w=((ar>pos[:,4:5])&(ar<=pos[:,5:6])).float()
                    terminal=diff[loc]
                    groups['mean'].append((w[:,None]@diff).squeeze(1)/w.sum(-1,keepdim=True))
                    groups['terminal'].append(terminal)
                    groups['unit'].append(top.short())
                    groups['oracle'].append(terminal.abs().topk(256,1).indices.short())
                    if l==0:row[0]=(r+layer.mlp.down_proj(a))[:,:small.shape[1]].contiguous()
                    if (j+1)%128==0:log('positions',l*len(chunk)+j+1,2*len(chunk))
                for name,values in groups.items():
                    y=t.cat(values)[:len(rows)]
                    if name in ['unit','oracle']:res[name+str(l)]=y.cpu().numpy()
                    else:
                        require(t.all(y.norm(dim=1)>0).item(),'nonzero')
                        y=t.nn.functional.normalize(y,dim=1).reshape(len(bank),6,-1)
                        grams=[]
                        for ix in indices:
                            x0=y[ix.tolist()].reshape(6*len(ix),-1)
                            grams.append((x0@x0.T).flatten())
                        res[name+str(l)]=t.cat(grams).cpu().numpy()
                log('B'+str(l),(l+1)*len(chunk),2*len(chunk))
        require(all(np.isfinite(x).all()for x in res.values())and sum(v.nbytes for v in res.values())<28*2**20,'size')
        log('saving',2,2);np.savez(d/'response.npz',**res)
if __name__=='__main__':
    spec=dict(SPEC53,cuda=True,probe='After high per-position product hit: test whether actual change at identical selected-head cut carries identity across name changes. P4553 edge has only common-name recipients. P4553 natural lacks product changes. Two blocks only, all 561 isolated forms and both prompts. Same uncut local B1 working point as in edge. Compare terminal and full suffix mean down-norm scaled product responses for 24 directed retrievals and paired roster changes. Primary no trigrams shared by epithets or common with science. Compare actual and predicted 256 lists within same name across frames, same common target across list contexts, cross alias vs same genus competitor, and strict matches. Relative to original mean. No tuning, post hoc, 28 MiB.')
    gpu(protocol('stamp',spec,['edge','natural','stamp'],['material','natural','edge','identity']),collect)
