from p4590_trajectory import *
from p4590_dose_seal import factors,sl
@t.inference_mode()
def run(p,d):
    r=Trial(p,d);J=t.tensor(sl,device='cuda');states={1.:r.x[J]}
    for l in range(40):
        if l==8:states.update({c:states[1.].clone()for c in factors})
        with r.net.block(l)as L:
            L.float().requires_grad_(False)
            for start in range(0,len(J),32):
                sub=slice(start,start+32);idx=J[sub]
                for c,h in states.items():
                    u=h[sub];q,k,v=r.parts(L,u);q,k=r.rotate(q,k)
                    def sd(w):return F.scaled_dot_product_attention(q,k,w.repeat_interleave(5,1),is_causal=True)
                    z=sd(v)
                    if c!=1 and 8<=l<20:
                        z=t.where((r.pos>=r.end[idx,None])[:,None,:,None],sd(v*(1+(c-1)*r.name[idx,None,:,None])),z)
                    post=u+L.self_attn.o_proj(z.transpose(1,2).reshape_as(u))
                    h[sub]=post+L.mlp(L.post_attention_layernorm(post))
        if l%2==1:r.log(f'B{l}',l+1,41)
    y=cpu(t.stack([r.scores(r.lens(h,J))for h in states.values()]))
    drift=float(abs(y[0]-np.load(D/'path1/local/scores.npz')['full'][sl]).max())
    np.savez(d/'scores.npz',y=y,idx=sl,factors=list(states))
    print('drift',drift)
    need(np.isfinite(y).all()and drift<.0002,'quality')
    r.log('done',41,41)
if __name__=='__main__':
    seal=jsonread(D/'dose_seal.json')
    for k,v in seal['files'].items():check(D/k,v)
    stage90(sys.argv[-1],run,dict(factors=factors,plan=sha(D/'dose_seal.json')))
