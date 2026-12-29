from p4747_panel import *
prior=R; R=P/'p4748'
def verify():
    check_write(R,18<<30)
    srcs={}
    for d in [read(prior/'verified.json'),read(prior/'seal.json'),read(prior/'final.json')['sha256']]:
        for k,v in d.items():
            if k in srcs:assert v==srcs[k]
            srcs[k]=v
    for i,(k,v) in enumerate(srcs.items()):
        if i%20==0:print(time.strftime('%T'),i,len(srcs),flush=True)
        assert sha(ROOT/k)==v,k
    write(R/'verified.json',srcs)
if __name__=='__main__':verify()
