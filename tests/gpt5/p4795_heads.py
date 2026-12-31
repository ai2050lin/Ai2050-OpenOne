from p4667_run import s,t,runner,ar,cpu,gpu,Cache
from transformers.models.glm.modeling_glm import apply_rotary_pos_emb
def readout(q,k,v,rot,p,mask,actual):
    n=len(q);i=ar(n)
    q=q.view(n,1,32,128).transpose(1,2)
    c,d=(z[0,p][:,None]for z in rot)
    q,_=apply_rotary_pos_emb(q,q,c,d)
    h=ar(32)//16
    score=(q@k[:,h].transpose(-1,-2)).squeeze(2)/128**.5
    att=score.masked_fill(ar(k.size(2))[None,None]>p[:,None,None],-t.inf).softmax(-1)
    compare=(att[:,:,None]@v[:,h]).reshape(n,-1)
    err=float((compare-actual).abs().max())
    assert err<.01,err
    m=att*mask[:,None]
    u=(m[:,:,None]@v[:,h]).squeeze(2)
    return m,u,err
def measure(b,x,p,mask,past,q,a):
    k,v=past.full
    m,u,e=readout(q,k,v,s.rot,p,mask,a)
    wo=b.self_attn.o_proj.weight.T.reshape(32,128,-1)
    y=t.bmm(u.transpose(0,1),wo)
    return cpu(t.stack((m.sum(-1),y.norm(dim=2).T))),e
