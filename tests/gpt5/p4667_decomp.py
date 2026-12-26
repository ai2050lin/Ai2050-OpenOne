from p4667_eval import *
def extra(tag):
    path=B/(tag[0]+'x')
    for f,h in read(path/'done.json').items():assert sha(path/f)==h
    rr=read(B/(tag+'_cross.json'))
    raw=np.load(path/'cross.npz')
    lookup=list(raw['names'])
    def eff(k,q):return raw['scores'][lookup.index('D'+str(k)+q)].astype(float)-b
    ids,r,d,g=[np.array([v[j]for v in rr])for j in ['i','role','frame','gold']]
    a,b=raw['clean'].astype(float),raw['bad'].astype(float)
    obs=raw['scores'];src=raw['src']
    result={'audit':read(path/'audit.json')}
    for frame in ['B','C']:
        valid=(ids<len(panel))&(d==frame)
        out={};result[frame]=out
        out['accuracy']=[]
        for j in range(5):
            h=valid&(g!=None)&(r==j)
            sl=slice(11) if j!=4 else slice(11,13)
            out['accuracy'].append(int((a[h,sl].argmax(-1)==g[h]).sum()))
        ratios={}
        for k in layers:
            row={};out[str(k)]=row
            y=np.stack([np.stack([eff(k,f'x{i}_{j}')for j in range(7)],1)for i in range(3)],1)
            own=y[:,0]
            z=r[valid]
            m=rms(color(own[valid]))
            other=np.array([[float(i!=j and i in groups(j))/(len(groups(j))-1)for i in range(7)]for j in z])
            row['primary']=ci(m[np.arange(len(z)),z]-(m*other).sum(-1),ids[valid])
            inc=own[valid,z];q=np.where(valid)[0]
            hit=(a[q,:11].argmax(1)!=b[q,:11].argmax(1))
            row['restore11']=[int(hit.sum()),int(((a[q,:11].argmax(1)==(inc+b[q])[:,:11].argmax(1))&hit).sum())]
            eligible=(g!=None)&valid
            count=np.zeros(4,int)
            for h in np.where(eligible)[0]:
                sl=slice(11) if r[h]!=4 else slice(11,13)
                v0=a[h,sl].argmax();v1=b[h,sl].argmax();v2=(b[h]+own[h,r[h]])[sl].argmax()
                if v0==g[h]:
                    count+=[1,v0!=v1,v0!=v1 and v0==v2,v0==v1 and v0!=v2]
            row['correct']=count.tolist()
            for i,j in [(0,1),(2,3),(2,4),(3,4)]:
                p=np.where(valid&(r==i))[0];q=np.where(valid&(r==j))[0]
                assert (ids[p]==ids[q]).all()
                def fetch(h,target):
                    k0=(r[src[:,h]]==target).argmax(0)
                    assert (r[src[k0,h]]==target).all()
                    return y[h,k0]
                qi=own[p];qj=fetch(p,j);pi=fetch(q,i);pj=own[q]
                vals={}
                row[roles[i]+'_'+roles[j]]=vals
                for axis,sc in [('red',red),('color',color)]:
                    total=sc(qi-pj)
                    writepart=.5*sc(qi-qj+pi-pj)
                    readpart=.5*sc(qi-pi+qj-pj)
                    cross=sc(qi-qj-pi+pj)
                    assert abs(total-writepart-readpart).max()<1e-9
                    denom=(total**2).sum()
                    join=sc(eff(k,f'pair{i}{j}')-own[:,i]-own[:,j])[np.r_[p,q]]
                    scale=sc(own[:,i]+own[:,j])[np.r_[p,q]]
                    vals[axis]=[float((v*total).sum()/denom)for v in [writepart,readpart]]+[float(np.linalg.norm(cross)/np.sqrt(denom)),float(np.linalg.norm(join)/np.linalg.norm(scale)),float(np.sqrt((total**2).mean()))]
                    if axis=='red':
                        fam=np.array([panel[ix]['family']for ix in ids[p]])
                        num,den=np.array([[np.sum((writepart*total)[fam==f]),np.sum((total**2)[fam==f])]for f in sorted(set(fam))]).T
                        ix=np.random.default_rng(4667).integers(0,len(num),(5000,len(num)))
                        vals['allocation95']=np.quantile(num[ix].sum(1)/den[ix].sum(1),[.025,.975]).tolist()
                        vals['groupwise']=((writepart*total).sum(0)/(total**2).sum(0)).tolist()
                        paired=num[ix].sum(1)/den[ix].sum(1)
                        if k==20:ratios[i,j]=paired
                        if k==34:vals['rise95']=np.quantile(paired-ratios[i,j],[.025,.975]).tolist()
                if i==0:
                    vals['example']=[red(h[0]).tolist()for h in (qi,qj,pi,pj)]
    write(B/(tag+'_decomp.json'),result)
if __name__=='__main__':
    for tag in sys.argv[1:]:extra(tag)
