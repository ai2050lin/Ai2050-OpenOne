"""Within-layer Jacobian along the actual change in query, holding the whole receiving cache fixed."""
from p4804_lock import *
from scipy.special import softmax
import torch
from transformers.models.glm.modeling_glm import GlmRotaryEmbedding,apply_rotary_pos_emb
from transformers import AutoConfig
def check():
    d=read(R/'test.json');f=np.load(R/'base/trace.npz')
    n=len(d['seq']);cfg=AutoConfig.from_pretrained(MODELS['glm'],local_files_only=True)
    p=np.array([len(x)-1 for x in d['seq']]);valid=np.arange(max(p)+1)[None]<=p[:,None]
    mask=np.array([[j in r for j in range(max(p)+1)]for r in d['spans']])
    cs=GlmRotaryEmbedding(config=cfg)(torch.zeros(1,1),torch.tensor(p)[None])
    pos=[a[0,:,None]for a in cs]
    alt=np.arange(n).reshape(-1,3)[:,[1,2,0]].ravel()
    typ=np.array([r['form']==2 and r['split']=='T'for r in d['rows']])
    table=[];err=0.;obs=[]
    for j in range(20,26):
        l=str(j);heads=d['heads'][l]['heads']
        q=torch.tensor(f['q'+l].reshape(n,32,128)[:,heads,None,:])
        rot=apply_rotary_pos_emb(q,q,*pos)[0].numpy()[:,:,0].astype(float)
        m=f['mass'+l][:,heads];k=f['k'+l][:,np.array(heads)//16];v=f['v'+l][:,np.array(heads)//16]
        dot=lambda x:np.einsum('nhc,nhwc->nhw',x,k)/128**.5
        sl=dot(rot);inc=dot(rot[alt]-rot)
        sm=lambda y:softmax(np.where(valid[:,None],y,-np.inf),-1)
        a=sm(sl);to=sm(sl+inc)
        er=float(abs(a*mask[:,None]-m).max());err=max(err,er);assert er<.001,er
        delta=a*(inc-(a*inc).sum(-1,keepdims=True))
        def values(y):return np.einsum('nhw,nhwc->nhc',y*mask[:,None],v)
        real=values(to-a);lin=values(delta)
        w=getW(f'model.layers.{l}.self_attn.o_proj.weight').T.reshape(32,128,-1)
        for u,h in enumerate(heads):
            direction=w[h]
            for t,tag in enumerate(('color-use','use-category','category-color')):
                ix=typ&(np.arange(n)%3==t)
                exact=real[ix,u]@direction;pred=lin[ix,u]@direction
                weight=to[ix,u]*mask[ix]
                table.append(dict(layer=j,head=h,pair=tag,n=int(ix.sum()),before=m[ix,u].sum(-1).mean(),Qonly=weight.sum(-1).mean(),whole=m[alt[ix],u].sum(-1).mean(),projectedNorm=np.linalg.norm(exact,axis=1).mean(),
                    tangentSkill=1-((exact-pred)**2).sum()/(exact**2).sum(),cos=float((exact*pred).sum()/np.linalg.norm(exact)/np.linalg.norm(pred))))
        # Check the consistency of the shared prefix K/V, separately from the question.
        for tag,y in [('K',k),('V',v)]:
            e=float(np.max(np.abs(y-y[alt])*mask[:,None,:,None]));assert e<.01
            obs.append(dict(layer=j,source=tag,error=e))
    save(atlas/'query.csv',table);save(atlas/'prefix.csv',obs);print('errors',err,max(v['error']for v in obs))
if __name__=='__main__':check()
