from p4655_score import *
def detail(tg):
    path=B/(tg[0]+'4')
    z=np.load(path/'reverse.npz');v=z['cos'];k=z['layers']
    rows=read(B/(tg+'.json'))
    w=np.array([len(rows[i*8]['ids'])for i in ids]);m=w==w[np.arange(N)^1]
    output={}
    for lo,hi in [(8,14),(26,32)]:
        a=v[(k>=lo)&(k<hi)].mean((0,3));assert a.shape==(5,N,2)
        c=a[:,:,1]-a[:,:,0]
        r=c[1:].mean(0)
        output[lo]=dict(reverse=boot(c[0]),per_random=[boot(x)for x in c[1:]],random=boot(r),
            reverseMinusRandom=boot(c[0]-r),reverseLength=bootstrap(c[0,m],group[m]),randomLength=bootstrap(r[m],group[m]),
            rice=a[:,example,:].tolist())
    write(B/(tg+'_reverse.json'),output);print(tg,[(d['reverse'],d['random'],d['reverseMinusRandom']) for d in output.values()])
if __name__=='__main__':
    import sys
    for t in sys.argv[1:]or tags:detail(t)
