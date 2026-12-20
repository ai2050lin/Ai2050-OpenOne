"""Freeze B0 average attention and static unit selectors without opening the causal evaluation."""
from p4543_base import *
def run(p,d,ids,w):
    t,old,log=engine.gpu_entry(d,seconds=900);diff=descriptors(ids)[1]
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        hs,pos,mask,rot=prepare(t,net,dict(meta=dict(qid=ids)))
        acc={};err=[]
        with net.block(0)as layer:
            down=layer.mlp.down_proj.weight.float()
            for i,x in enumerate(hs):
                sl=slice(i*8,i*8+8);sel=t.tensor(diff[sl],device='cuda')
                wt=t.tensor(w[sl],device='cuda')[:,None]
                q,k,v,h,b,op,fn=parts(t,net,layer,x,mask,rot)
                a=diagonal(t,q,k,mask,layer.self_attn)
                y=x+op(h);g,u,z,m=fn(y)
                require(t.equal(y+m,old.apply(layer,x,mask,rot)),'MLP and attention')
                _,_,r,n=fn(x+op(b))
                # Selectors use identical Y positions for zW, zP. Swapping paired rows is orientation symmetric.
                dm=(m.float()-n.float())*sel[:,:,None]
                dz=z.float()-r.float()
                score=((dm@down)*dz).sum(1)/sq(dm).sum(1,keepdim=True).clamp_min(1e-10)
                err.append(abs(1-score.sum(1)))
                def avg(v):return (v*sel[:,:,None]).sum(1)/sel.sum(1)[:,None]
                alpha=avg(a.transpose(1,2))
                beta=avg((h.float()-a[:,:,:,None]*v.float()).transpose(1,2).flatten(2))
                for key,value in dict(score=score,amplitude=avg(z.float().square()),alpha=alpha,beta=beta).items():
                    acc[key]=acc.get(key,0)+(wt*value.double()).sum(0)
                if i%40==0:log('fit',i+1,len(hs))
            values={k:v.cpu().numpy()for k,v in acc.items()}
            values.update(down=down.norm(dim=0).cpu().numpy(),drift=t.cat(err).cpu().numpy(),ids=ids,weights=w)
            require(np.isclose(w.sum(),1)and np.isfinite(values['score']).all()and np.max(values['drift'])<.05,'projection closure')
            np.savez(d/'fit.npz',**values)
        log('done',len(hs),len(hs))
if __name__=='__main__':
    ids,w=dev();p=protocol(sys.argv[1],dict(**SCOPE,stage='B0 calibration only, allow 5% BF16 product roundoff, 900s limit'),['discover'])
    p.update(ids=ids.tolist(),families=sorted(set(split()[1])))
    gpu(p,run,ids,w)
