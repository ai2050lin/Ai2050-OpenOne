from p4610_lead import *
@t.no_grad()
def run():
    assert s.tag=='qwen'
    chosen=[];omit=set([23502,54647,1552,5874,1877,38,198])
    for f in [verify('lead1')/'micro.npz',verify('triple1')/'b6.npz']:omit.update(np.load(f)['tokens'].tolist())
    count=collections.Counter(k for r in read(P/'p4598/panel.json')['rows']for k in r['token'])
    chosen=[k for k,c in count.most_common()if k not in omit][:128];assert len(chosen)==128
    ids=[[k]for k in chosen]
    x,last=inputs(ids)
    C=[731,1016,2994];candidates=[488,1496,3763];ctrl=[489,1497,3764]
    # predictions before processing through B7 to B19
    def approx(h):
        scale=s.load('model.layers.19.post_attention_layernorm.weight')
        g=s.load('model.layers.19.mlp.gate_proj.weight',11380)
        v=s.load('model.layers.19.mlp.up_proj.weight',11380)
        q=h/(h.square().sum(-1,keepdim=True)/s.H+s.net.config.rms_norm_eps).sqrt()*scale[C]
        return t.nn.functional.silu(q@g[C])*(q@v[C])
    for j in range(20):
        with s.layers(j)as z:
            l=z[0]
            if j<6:x=s.block(l,x)
            elif j==6:
                y,u,o,g,v=step(l,x)
                p=l.post_attention_layernorm(x+o)
                volt=[u[:,0,6972]]
                for ix in (candidates,ctrl):
                    mask=p.clone();mask[...,ix]=0
                    a=mask@l.mlp.gate_proj.weight[6972];b=mask@l.mlp.up_proj.weight[6972]
                    volt.append((t.nn.functional.silu(a)*b)[:,0])
                ko=y-u[...,6972,None]*l.mlp.down_proj.weight[:,6972]
                h=ko.repeat(9,1,1).view(9,128,1,-1)
                for arm in range(8):
                    for r,c in enumerate(C):
                        if arm&(1<<r):h[arm,:,:,c]=y[:,:,c]
                h[8]=y
                h7=h[:,:,0,C]
                assert h7.shape==(9,128,3)
                pred=approx(h7)
                prior=t.from_numpy(np.load(B/'triple1/path.npy')[0]).cuda()
                np.savez(s.out/'forecast.npz',tokens=chosen,pred=pred.cpu(),old=approx(prior).cpu(),h7=h7.cpu(),upstream=t.stack(volt).cpu())
                write(s.out/'seal.json',dict(time=time.strftime('%T'),sha=sha(s.out/'forecast.npz')))
                x=h.reshape(-1,1,s.H)
            elif j<19:x=s.block(l,x)
            else:
                y,u=s.tapped(l,x)
                np.save(s.out/'truth.npy',u[:,0,11380].view(9,128).cpu().numpy())
        if j%4==2:s.log('prefix model '+str(j),5+5*j)
if __name__=='__main__':start(run)
