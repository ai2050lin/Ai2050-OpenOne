"""Forward changes to word vs later positions in the skip only, each from a natural context."""
from p4656_early import *
@t.no_grad()
def run():
    rr=begin()[360:];_,last,im=tensors(rr);n=len(rr)
    p=cache('1');v=cache('2')
    truth=np.load(v/'y.npy')[90:]
    X=t.tensor(np.load(p/'in7.npy')[360:],device=C)
    layout=[[-1,-1,-1]];offset=last[:,None]-t.arange(s.W,device=C)
    donors=[t.arange(n,device=C)^bit for bit in [2,1]]
    Y=t.empty(19,n,s.W,s.H,device=C)
    Y[0]=X;del X
    for k in range(7,40):
        if k in (8,14,26):
            seq=[(i,m)for i in [0,1]for m in [1,2,3]]
            masks=[]
            for i,m in seq:
                j=3-i
                assert ((im!=im[donors[i]])==(offset==j)).all()
                masks.append(((offset==j)&bool(m&1))|((offset<j)&(offset>=0)&bool(m&2)))
            with s.layers(k)as (l,):
                orig=Y[0].clone()
                # Existing conditions including the natural anchor.
                for chunk in Y[:len(layout)].view(-1,s.W,s.H).split(40):
                    chunk.copy_(s.block(l,chunk))
                for i in range(0,n,40):
                    a=slice(i,i+40)
                    att,_=l.self_attn(hidden_states=l.input_layernorm(orig[a]),attention_mask=None,position_ids=None,past_key_values=None,use_cache=False,position_embeddings=s.rot)
                    for j,(u,m)in enumerate(seq):
                        mid=att+t.where(masks[j][a,:,None],orig[donors[u][a]],orig[a])
                        Y[len(layout)+j,a]=mid+l.mlp(l.post_attention_layernorm(mid))
                del orig
            layout.extend([[k,i,m]for i,m in seq])
        else:s.fwd(Y[:len(layout)].view(-1,s.W,s.H),k,40)
        if k in [7,8,14,26] or k%3==0:s.log('residual B%d'%k,int(98*(k-6)/33))
    y=arr(s.score(Y.flatten(0,1),last.repeat(len(Y)))).reshape(19,2,38,4,11)
    check=float(abs(y[0].reshape(76,4,11)-truth).max())
    assert np.isfinite(y).all()and check<.002
    write(s.out/'conditions.json',layout);np.save(s.out/'effects.npy',y)
    write(s.out/'errors.json',dict(replay=check));s.log(str(check),99)
if __name__=='__main__':launch56(run)
