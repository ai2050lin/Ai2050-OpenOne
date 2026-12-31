"""B14 capture must end before the layer norm is replayed on 9 positions. No GPU outputs from main."""
from p4783_panel import *
name='retry';dest=R/name
def capture(b,d,pack):
    post=[]
    def watch(m,args):
        if hasattr(d,'post'):return
        x=args[0];i=x83.ar(len(x))+sum(len(u)for u in post)
        post.append(x[x83.ar(len(x))[:,None],d.pos[i,:9]].clone())
        if sum(len(u)for u in post)==d.n:d.post=x83.t.cat(post)
    h=b.post_attention_layernorm.register_forward_pre_hook(watch)
    try:x83.cut(b,d,pack)
    finally:h.remove()
    del d.post
if __name__=='__main__':
    if 'seal'in sys.argv:
        assert not (R/'retry_seal.json').exists()
        write(R/'retry_seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [src/'p4783_retry.py',R/'seal.json',*M.glob('*')]})
    else:
        import p4783_main as x83
        x83.start=capture;x83.M=dest
        x83.runtime.run(x83.run,name)
