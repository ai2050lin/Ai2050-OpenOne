from p4590_trajectory import *
windows={'normal':(8,40),'midBoth':(8,20),'earlyBoth':(20,28),'gate':(32,40),'up':(32,40),'both':(32,40),'attention':(32,40)}
@t.inference_mode()
def run(p,d):
    r=Trial(p,d)
    J=t.tensor((4*E[:,None]+np.arange(4)).ravel(),device='cuda')
    x=r.x[J];states={('full',0):x}
    for l in range(40):
        for arm,(start,stop) in windows.items():
            if l==start:
                for sign in [1,-1]:
                    states[arm,sign]=(x if l==8 else states['normal',sign]).clone()
        with r.net.block(l) as L:
            L.float().requires_grad_(False)
            for start in range(0,len(J),32):
                sl=slice(start,start+32);idx=J[sl];dest=(r.I[:len(idx)],r.end[idx]+6)
                for (arm,sign),h in states.items():
                    u=h[sl];q,k,v=r.parts(L,u);q,k=r.rotate(q,k)
                    def sd(w):return F.scaled_dot_product_attention(q,k,w.repeat_interleave(5,1),is_causal=True)
                    z=sd(v)
                    if sign and 8<=l<20:
                        z=t.where((r.pos>=r.end[idx,None])[:,None,:,None],sd(v*(1+sign*.05*r.name[idx,None,:,None])),z)
                    att=L.self_attn.o_proj(z.transpose(1,2).reshape_as(u))
                    active=sign and l<windows[arm][1]
                    if active and arm=='attention':att[dest]=natural_att
                    post=u+att;n=L.post_attention_layernorm(post);M=L.mlp;m=M(n)
                    if not sign:
                        natural_att=att[dest];natural_m=m[dest];natural_n=n[dest]
                    elif active and arm.lower().endswith('both'):
                        m[dest]=natural_m
                    elif active and arm in ('gate','up'):
                        g=M.gate_proj(natural_n if arm=='gate' else n[dest])
                        up=M.up_proj(natural_n if arm=='up' else n[dest])
                        m[dest]=M.down_proj(F.silu(g)*up)
                    h[sl]=post+m
        if l%2==1:r.log(f'B{l}',l+1,41)
    out={arm+str(s):cpu(r.scores(r.lens(h,J)))for (arm,s),h in states.items()}
    np.savez(d/'scores.npz',J=cpu(J),**out)
    ref0=np.load(D/'path1/local/scores.npz')
    drift=max(float(abs(out[k]-ref0[a][cpu(J)]).max())for k,a in zip(['full0','normal1','normal-1'],['full','plus','minus']))
    print('replay',drift)
    need(drift<.0002 and all(np.isfinite(v).all()for v in out.values()),'replay')
    r.log('done',41,41)
if __name__=='__main__':
    parent=verify90('path1')
    stage90(sys.argv[-1],run,dict(windows=windows,plan=sha(D/'clamp.md'),path=sha(parent/'index.json')))
