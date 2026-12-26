"""Post hoc. How much of the predictable difference survives replacing both names?"""
from p4624_score import *
def main():
    check_write(Z,1<<22)
    a=np.load(done('probe1')/'probe.npz')
    p=np.load(Z/'forecast.npz')
    ids=a['ids'];v=panel();cfg=read(Z/'design.json')
    report={}
    def grams(w):
        n=w.lower()
        return {n[i:i+2] for i in range(len(n)-1)}
    def shared(i):
        a,b,c,d=[grams(w)for w in v[i]['names']]
        return len((a|b)&(c|d))
    eq=np.load(Z/'errors.npz')['match'].any(1)
    for reg,sl in [('prefix',slice(0,9)),('query',slice(9,15))]:
        g=contrast(vectors(a['grad'][:,:,:,sl]))
        def align(u):
            return ((u[:,:,0]*u[:,:,1]).sum(-1)/np.sqrt(mag(u[:,:,0])*mag(u[:,:,1]))).mean(1)
        b=p['basis'][:,sl].reshape(96,-1)
        exact=align(g)
        out={}
        for name,ix in [('all',np.ones(len(ids),bool)),('lengthTie',eq),('noBigram',np.array([shared(i)==0 for i in ids]))]:
            tab=dict(n=int(ix.sum()),cos=ci24(exact[ix]))
            for m in ('form','hs0','hs14','hs19'):
                h=(p[m].astype('f')@b).reshape(g.shape)
                def gain(pred):
                    loss=mag(g-pred);base=mag(g);t=base[ix].mean()
                    return ci24((base[ix]-loss[ix])/t)
                tab[m]=dict(own=gain(h),other=gain(h[:,:,::-1]),resid=ci24(align(g-h)[ix]))
            out[name]=tab
        report[reg]=out
        print(reg,[(k,val['n'],val['cos'],val['hs14']['other'])for k,val in out.items()])
    write(Z/'alias.json',report)
if __name__=='__main__':main()