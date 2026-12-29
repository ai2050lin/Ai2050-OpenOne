"""Resource retry after first Qwen B24 safety stop. GLM attention writes post-self norm."""
import p4746_run as m
from p4746_run import *
oldlog=s.log
def release(label,i):
    t.cuda.empty_cache()
    oldlog(label,i)
def actual_taps(block,x,mask=None):
    side=[]
    o=getattr(block,'post_self_attn_layernorm',block.self_attn.o_proj)
    h=o.register_forward_hook(lambda m,a,res:side.append(res))
    try:out=block(x,position_embeddings=s.rot,attention_mask=mask,use_cache=False)
    finally:h.remove()
    return out,side[0]
if __name__=='__main__':
    assert sha(Path(__file__))==read(R/'retry.json')['retry']
    s.log=release
    m.taps=actual_taps
    if sys.argv[1]=='serial':run_serial(__file__)
    else:
        go(sys.argv[1])
        if sys.argv[1]=='qwen':
            assert read(R/'qwen/early.json')['sha']==read(R/'failure1/early.json')['sha']
