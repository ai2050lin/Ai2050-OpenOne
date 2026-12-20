"""Sums in the original residual basis with explicit scale, BF16 and group pooling residuals."""
from p4517_native import *
from scipy.special import softmax,logsumexp
def B17(bits):
    need(bits.dtype==np.uint16,'BF16')
    return np.left_shift(bits.astype(np.uint32),16).view(np.float32)
def pairs17(q,m,z,full,base,alt):
    c,t,w=split17(q,m,z,full,base)
    a=m['a'];p=read(D17/'questions.json');ix={r['j']:i for i,r in enumerate(p)}
    pairs=[]
    for key in ('taxon','common','syn'):
        for h,v in enumerate(m['alt'] if key=='syn' else a):
            if key=='syn' and v['kind']!='syn':continue
            j=v['j'] if key=='syn' else h;u=a[j];k=int(key=='common')
            for d,f in enumerate((1,4)):
                name=v['name'] if key=='syn' else v[key]
                ctrl=name.split()[0] if not k else name.split()[-1]
                end=m['ids'][name,f];start=m['ids'][ctrl,f]
                if key!='syn':need(end==full[j,k,f] and start==base[j,k,d],'lookup')
                pairs.append(dict(j=j,role=key,layout=['NP','PN'][d],old=ix[start],new=ix[end],name=name,base=ctrl,taxon=u['taxon'],genus=u['genus'],
                    family=u['family'],group=str(c[j]),strict=u['strict'],reference=inv.HUES[u['gold']],baseTop=names16(w[start]),newTop=names16(w[end])))
    return p,pairs
def secant17(q,logits,old,new):
    bounds=np.cumsum([0,*map(len,q['design']['choices'])])
    knots,weights=np.polynomial.legendre.leggauss(32);knots=(knots+1)/2;weights=weights/2
    coeff=np.zeros_like(logits[old]);ds=[]
    for l,h in zip(bounds,bounds[1:]):
        u=logits[old,l:h];v=logits[new,l:h]
        ds.append(logsumexp(v,1)-logsumexp(u,1))
        coeff[:,l:h]=np.sum(softmax(u[:,None]+(v-u)[:,None]*knots[None,:,None],axis=-1)*weights[None,:,None],1)
    return np.stack(ds,1),coeff,bounds[:-1]
def raw17(m,j,l):
    nd=m['idx'][j];out=np.empty((len(j),5120),np.uint16)
    for k,d in enumerate([DG,OD,RD,D16]):
        a=np.flatnonzero(nd[:,0]==k)
        v=np.load(d/f'hs{l}.npy',mmap_mode='r');out[a]=v[nd[a,1],3]
    return B17(out)
def data17(q,m,z,full,base,alt):
    questions,p=pairs17(q,m,z,full,base,alt)
    ids=np.array([v['j']for v in questions]);old=np.array([v['old']for v in p]);new=np.array([v['new']for v in p])
    readout=np.load(D17/'readout.npy').astype(float);final=raw17(m,ids,40).astype(float)
    scale=1/np.sqrt((final**2).mean(1)+read(D17/'header.json')['eps'])
    logits=np.load(D17/'token.npy').astype(float)
    diff,coeff,beg=secant17(q,logits,old,new)
    avg=(scale[new]+scale[old])*.5;raw=final@readout.T
    return p,ids,old,new,readout,scale,logits,diff,coeff,beg,avg,raw
def account17(q,log):
    m,z,full,base,alt,_=layout17()
    stage=check17(G17)
    p,ids,old,new,readout,scale,logits,diff,coeff,beg,avg,raw=data17(q,m,z,full,base,alt)
    def group(x):return np.add.reduceat(x*coeff,beg,axis=-1)
    def project(x):return group((x[new]-x[old])*avg[:,None])
    err=float(abs(group(logits[new]-logits[old])-diff).max())
    need(err<1e-6 and np.max(abs(diff-(z[ids[new],:11]-z[ids[old],:11])))<1e-5,'quadrature')
    rho=group((raw[new]+raw[old])*.5*(scale[new]-scale[old])[:,None])
    low=logits-raw*scale[:,None];rounding=group(low[new]-low[old])
    initial=raw17(m,ids,0).astype(float)@readout.T
    need(abs(project(initial)).max()<1.e-10,'last token')
    d=L17/'local';first=sys.argv[1]=='local'
    grid=np.lib.format.open_memmap(d/'heads.npy',mode='w+'if first else 'r',shape=(40,len(p),40,11),dtype='f')
    mlp=[];att=[];direct=[];noise=[];headErr=[]
    before=initial
    for l in range(40):
        check_write(d,512*2**20)
        with np.load(D17/('b%d.npz'%l))as ar:
            mid=B17(ar['mid']).astype(float)@readout.T
            after=raw17(m,ids,l+1).astype(float)@readout.T if l<39 else raw
            att.append(project(mid-before));mlp.append(project(after-mid));before=after
            # Each head in FP32, direct unscaled token score, then paired symmetric inverse RMS and group secant.
            h=B17(ar['head']).reshape(-1,40,128);o=ar['o'].reshape(48,40,128)
            heap=np.empty((len(p),40,11),dtype='f')
            for k in range(40):
                heap[:,k]=project(h[:,k]@o[:,k].T)
            if first:grid[l]=heap;grid.flush()
            need(np.array_equal(grid[l],heap),'head replay')
            headErr.append(att[-1]-heap.sum(1,dtype=float))
            val=project(B17(ar['z'])@ar['down'].T)
            direct.append(val);noise.append(mlp[-1]-val)
        if l%3==0 or l==39:log('block'+str(l),l+1,40)
    att=np.stack(att);mlp=np.stack(mlp);hErr=np.stack(headErr);noise=np.stack(noise);direct=np.stack(direct)
    material=att.sum(0)+mlp.sum(0);numerical=hErr.sum(0)+noise.sum(0)+rounding
    close=float(abs(material+rho+rounding-diff).max())
    need(close<1.e-4,'closure')
    arrays=dict(att=att,mlp=mlp,headError=hErr,unitError=noise,tokenError=rounding,directMLP=direct,scale=rho,score=diff,coef=coeff,rms=avg)
    if first:np.savez(d/'components.npz',**arrays)
    with np.load(d/'components.npz')as r:
        for k,v in arrays.items():need(np.array_equal(v,r[k]),k)
    y=m['y'];table=[]
    for i,r in enumerate(p):
        j=r['j'];t=y[j];v=z[ids[old[i]],:11].copy();v[t]=-np.inf;competitor=v.argmax()
        def term(x):return float(x[i,t]-x[i,competitor])
        focus=dict(competitor=inv.HUES[competitor],change=term(diff),attention=term(att.sum(0)-hErr.sum(0)),mlp=term(direct.sum(0)),scale=term(rho),numerical=term(numerical))
        for k,v in [('att',att-hErr),('mlp',direct)]:
            for lo,hi in [(0,20),(20,28),(28,34),(34,35),(35,40)]:focus[k+str(lo)]=term(v[lo:hi].sum(0))
        table.append(dict(**r,**focus))
    summary=[]
    for role in ('taxon','common','syn'):
        for label in ['all','rescue','reverse','fail','retain']:
            sample=[i for i,r in enumerate(p)if r['role']==role and (label=='all' or r['group']==label)]
            if not sample:continue
            def mag(x):return float(abs(x[sample]).mean())
            summary.append(dict(role=role,group=label,n=len(sample),meanScore=mag(diff),absoluteError=mag(numerical),maxError=float(abs(numerical[sample]).max()),
                headError=mag(hErr.sum(0)),mlpError=mag(noise.sum(0)),tokenError=mag(rounding),meanScale=mag(rho)))
    main=summary[0]
    result=dict(order=digest(p),inputs=len(ids),comparisons=len(p),quadrature=err,closure=close,diagnostic=main,ok=bool(main['absoluteError']<.20))
    print(result,flush=True)
    return result,table,summary
if __name__=='__main__':stage17(L17,account17,dict(contract='Native preregistration. Use true token endpoint logits. 32-node Gauss-Legendre integral of group softmax along each output segment, quadrature error<1e-6. Average endpoint inverse RMS multiplies direct contributions, paired with inverse-RMS change times average unscaled score. Ledger closure 1e-4. Native head and MLP residual-addition rounding, final projection error and real scale effect all separate. No attribution to unique causal pathways.',
    roles='Two layout rows per original scientific name, common and scientific synonym vs own available generic-only controls. Do not treat as independent facts. For illustrative margin compare reference to highest nonreference generic group in that layout. Score uses 11 groups including white. No training. CPU 900s 512MiB.'),[G17,A17],['p4517_native.py'])
