from p4589_score import *
methods=M+['ordinal']
def ratios(x,ww):
    err=ww@x
    def r(j,d):return ci(1-err[:,j]/np.maximum(d,1e-20))
    best=np.argmin(err[0,:4])
    return dict(best=M[best],gain=r(4,err[:,best]),adaptive=r(4,err[:,:4].min(1)),ordinal=r(4,err[:,5]),position={k:r(i,err[:,0])for i,k in enumerate(methods)},mse=err[0].tolist())
def compare(d):
    validate(d);pred=np.load(D/'pred.npz');truth=goals(d,rows);seg=valid(rows);r,c=np.where(seg)
    piece=np.where((r%2)==0)[0];lens=seg[::2].sum(1)
    cuts=np.r_[0,lens.cumsum()[:-1]];N=len(test)
    need(np.array_equal((r[::1]//2)[r%2==0],np.repeat(np.arange(N*2),lens)),'row')
    ww=weights9(fam9);ew=weights9(fam9[E])
    out={};errors={}
    def aggregate(key,v):
        # input shape (method, name, frame, coordinate), plus paired sufficient statistics
        y=v.reshape(len(methods),N,2,2,-1)
        aa=(y*y).mean(-1).mean(2)
        diff=((y[:,:,0]-y[:,:,1])**2).mean(-1)
        return aa,diff
    def register(key,aa,diff):
        errors[key]=aa;errors[key+'_contrast']=diff
        out[key]={}
        for k,z in [('same',aa[:,:,0]),('swap',aa[:,:,1]),('formDiff',diff[:,:,1])]:
            out[key][k]=ratios(z.T,ww)
        out[key]['E']=ratios(aa[:,E,1].T,ew)
    def show(k):
        s=out[k]['swap'];print(k,s['best'],np.round(s['gain'],4),np.round(s['position']['interaction'],4),'form',round(out[k]['formDiff']['gain'][0],4),'E',round(out[k]['E']['gain'][0],4),flush=True)
    for key in ['natural','sens']:
        v=np.stack([pred[k+'_'+key][:,None]-truth[key].reshape(N*2,2,-1)for k in methods])
        register(key,*aggregate(key,v));show(key)
        # color pair used only at evaluation
        yy=v.reshape(len(methods),N,2,2,-1)
        def axis(t):return np.stack([t[:,i,:,:,label[i]]-t[:,i,:,:,ref[i]]for i in E],1)
        a=axis(yy);ee=(a**2).mean(2)
        out[key]['axisE']=ratios(ee[:,:,1].T,ew)
        b=np.stack([yy[:,j,:,:,label[i]]-yy[:,j,:,:,ref[i]]for i,j in zip(E,C)],1)
        out[key]['deltaEC']=ratios(((a-b)**2).mean(2)[:,:,1].T,ew)
    for l in layers:
        store={}
        for k in ['A','V']:
            key=k+str(l)
            y=truth[key];est=np.stack([pred[m+'_'+key]for m in methods])
            err=est[:,:,None]-np.stack([y[r%2==j]for j in range(2)],1)[None]
            store[k]=(y,est)
            avg=np.add.reduceat(err,cuts,axis=1)
            if k=='V':avg=avg/lens[None,:,None,None]
            _,diff=aggregate(key,avg)
            loss=np.add.reduceat((err**2).mean(-1),cuts,axis=1)/lens[None,:,None]
            aa=loss.reshape(len(methods),N,2,2).mean(2)
            register(key,aa,diff);show(key)
        def write(a,v):
            a=a.reshape(len(a),8,5,7)
            v=v.reshape(len(v),8,128)
            # accumulate across pieces at each KV group, preserving the five query heads
            z=np.zeros((len(lens),8,5,7,128),dtype='f4')
            for i in range(11):
                sel=np.where(lens>i)[0];ii=cuts[sel]+i
                z[sel]+=a[ii,:,:,:,None]*v[ii,:,None,None,:]
            return z.reshape(len(z),-1)
        aa,v=store['A'],store['V']
        true=np.stack([write(aa[0][r%2==j],v[0][r%2==j])for j in range(2)],1)
        y=np.stack([write(aa[1][j],v[1][j])[:,None]-true for j in range(len(methods))])
        k='write'+str(l);register(k,*aggregate(k,y));show(k)
        del y,true,err
    for k in ['A','V','write']:
        register(k,*[np.mean([errors[k+str(l)+s]for l in layers],0)for s in ['','_contrast']]);show(k)
    save(D/'compare.json',out);np.savez(D/'errors.npz',**errors)
if __name__=='__main__':
    with threadpool_limits(limits=4):compare(D/sys.argv[-1]/'local')
