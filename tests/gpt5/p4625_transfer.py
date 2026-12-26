from p4625_score import *
def coef():
    check_write(Y,1<<22)
    d=read(Y/'design.json');rr=d['test']
    x=np.load(valid25('fit2')/'d.npy',mmap_mode='r')
    out={}
    for key,sl in [('prefix',slice(9)),('query',slice(9,None))]:
        u=pair(x[:1,:,:,sl]).reshape(len(d['fit']),2,-1)
        def one(r):
            v=u[[a['family']!=r['family'] for a in d['fit']]]
            return (dot(v[:,0],v[:,1]).sum()/sq(v).sum(0)[::-1]).tolist()
        out[key]=[one(r)for r in rr]
    out['time']=time.strftime('%F %T')
    assert not (Y/'coeff.json').exists()
    write(Y/'coeff.json',out)
    print(out['time'],np.mean(out['prefix'],0),np.mean(out['query'],0))
def analyze():
    check_write(Y,1<<22)
    d=read(Y/'design.json');rr=d['test'];n=len(rr)
    x=np.load(valid25('test1')/'d.npy',mmap_mode='r')
    r0=read(Y/'coeff.json');out={}
    raw=np.load(Y/'record.npz')
    gs=groups(rr,raw['ok'])
    clean=np.array([not ((set(a[9:-7])|set(b[9:-7]))&(set(c[9:-7])|set(d[9:-7]))) for a,b,c,d in (r['tokens'] for r in rr)])
    gs['clean']=Group(rr,np.repeat(clean[:,None],2,1))
    for reg,sl in [('prefix',slice(9)),('query',slice(9,None))]:
        u=pair(x[:,:,:,sl]).reshape(len(x),n,2,-1)
        z=u[0];other=z[:,::-1]
        nrg=sq(z)
        error=sq(z-np.array(r0[reg])[:,:,None]*other)
        orig=z-u[7]
        odd=(u[9]-u[10])/2
        even=(u[9]+u[10])/2-u[7]
        inc=u[9]-u[7]
        sqe=sq(orig)
        table=out[reg]={}
        for k,g in gs.items():
            if not g.n:continue
            x0=dict(count=g.count,partial=g.ratio(nrg-error,nrg),direct=g.ratio(nrg-sq(z-other),nrg),
              early=g.ratio(nrg-raw[reg+'_hs14'],nrg),
              odd=g.ratio(2*dot(orig,odd),sqe),even=g.ratio(2*dot(orig,even),sqe),cost=g.ratio(sq(inc),sqe),
              recover=g.ratio(sqe-sq(z-u[9]),sqe))
            table[k]=x0
            assert abs(x0['odd'][0]+x0['even'][0]-x0['cost'][0]-x0['recover'][0])<.0001
        print(reg,table['all'])
    write(Y/'transfer.json',out)
if __name__=='__main__':
    if sys.argv[1]=='fit':coef()
    else:analyze()
