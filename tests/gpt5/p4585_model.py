"""Immutable local Qwen BF16 weights, FP32 working copy, tied gradients across all positions."""
from p4585_base import *
import contextlib
MAT=R85/'panel.json'
def panel():
    check_write(P,12*2**30)
    a=jsonread(PA);plants=a['plants'];s=np.load(CA/'score.npy')[:,9].argmax(-1).reshape(-1,2,2,2)
    ids=np.flatnonzero(np.array([x['gold']==9 for x in plants[::2]])&(s[:,:,:,0]==9).all((1,2)))
    chosen={};out=[];examples=[]
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    for i,idx in enumerate(ids):
        pair=plants[idx*2:idx*2+2];examples.append(pair)
        chosen.setdefault(pair[0]['family'],i)
        for z in pair:
            for form,name in enumerate(z['names']):
                for k,(f,suffix)in enumerate([(a['prefix'][0],a['suffix']),('Garden reference card.\nPlant name\n','\nTypical blossom color: "'),(a['prefix'][1],'\nUsual leaf color: "')]):
                    text=f+name+suffix;tokens=tok.encode(text).ids;start=len(tok.encode(f).ids);end=start+len(z['token'][form])
                    need(tokens==tok.encode(f).ids+z['token'][form]+tok.encode(suffix).ids,'boundary')
                    out.append(dict(text=text,ids=tokens,start=start,end=end,form=form,q=k,id=z['id']))
    sel=sorted(chosen.values());W=max(len(x['ids'])for x in out)
    need(len(ids)==96 and len(sel)==26 and W<=36,'panel')
    save(MAT,dict(examples=examples,oldIndex=ids.tolist(),selected=sel,rows=out,width=W))
    print('pairs',len(ids),'families',len(sel),'n',len(out),'width',W,'selected',sel)
def data(p,d):
    _,old,log=b.entry(d)
    doc=jsonread(MAT);check(MAT,p['design']['material'])
    r=doc['rows'];W=doc['width']
    ids=t.tensor([x['ids']+[0]*(W-len(x['ids']))for x in r],device='cuda')
    net=old.Stream(p['snapshot'])
    t.set_float32_matmul_precision('highest')
    net.net.requires_grad_(False)
    net.net.model.norm.float()
    hues=p['choices']
    colors=net.net.lm_head.weight[t.tensor(sum(hues,[]),device='cuda')].detach().float().contiguous()
    net.net.lm_head.to_empty(device='meta')
    with t.no_grad():x0=net.net.model.embed_tokens(ids).float().contiguous()
    net.net.model.embed_tokens.to_empty(device='meta')
    rot=net.rope(x0[:1],t.arange(W,device='cuda')[None])
    last=t.tensor([len(x['ids'])-1 for x in r],device='cuda')
    def score(h,ix):
        z=h[t.arange(len(h),device='cuda'),last[ix]]
        logits=F.linear(net.net.model.norm(z),colors)
        return t.stack([v.logsumexp(-1) for v in logits.split(list(map(len,hues)),dim=-1)],1)
    @contextlib.contextmanager
    def group(lo,hi):
        with contextlib.ExitStack()as e:
            L=[e.enter_context(net.block(i)).float().requires_grad_(False)for i in range(lo,hi)]
            yield L
        t.cuda.empty_cache()
    def block(L,x,patch=None,taps=None):
        a=L.self_attn;h=L.input_layernorm(x)
        q=a.q_norm(a.q_proj(h).view(len(x),W,40,128))
        k=a.k_norm(a.k_proj(h).view(len(x),W,8,128))
        q,k=net.rotate(q.transpose(1,2),k.transpose(1,2),*rot)
        v=a.v_proj(h)
        z=F.scaled_dot_product_attention(q,k.repeat_interleave(5,1),v.view(len(x),W,8,128).transpose(1,2).repeat_interleave(5,1),is_causal=True)
        z=z.transpose(1,2).reshape_as(x)
        o=a.o_proj(z)
        if taps is not None:taps.extend([(h,v),(z,o)])
        x=x+o
        if patch is not None:x=x+patch('O',z)
        h=L.post_attention_layernorm(x)
        u=F.silu(L.mlp.gate_proj(h))*L.mlp.up_proj(h)
        w=L.mlp.down_proj(u)
        if taps is not None:taps.append((u,w))
        x=x+w
        return x if patch is None else x+patch('D',u)
    t.cuda.empty_cache()
    return doc,log,ids,x0,score,group,block
def margin(scores):return scores[...,1]-scores[...,9]
def launch(tag,fn,**kw):go(tag,fn,material=sha(MAT),**kw)
if __name__=='__main__':panel()
