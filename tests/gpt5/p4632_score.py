from p4632_jet import *
from p4632_facts import ci
def interval(x,b=None,a=.05,root=False):
    if b is None:return ci(x,a)
    x=np.asarray(x);b=np.asarray(b)
    ix=np.random.default_rng(4632).integers(len(x),size=(5000,len(x)))
    u=np.r_[x.mean(),x[ix].mean(1)]/np.r_[b.mean(),b[ix].mean(1)].clip(1e-20)
    if root:u=np.sqrt(u)
    return [float(u[0]),*np.quantile(u[1:],[a/2,1-a/2]).tolist()]
def run():
    check_write(D,2<<30)
    f=done32('jet1');pp=read(f/'pick.json')
    v=np.load(f/'moment.npy').astype(float)
    late=(D/'tail1/done.json').exists()
    if late:y=np.load(done32('tail1')/'scores.npy').astype(float)
    out={}
    for tag in ['dual','sci','common','protect','order','type']:
        idx=[j for j,p in enumerate(pp)if (p['panel']==tag or p['panel']=='dual' and tag in ('sci','common') and p['form']==int(tag=='common'))]
        n=2 if tag in ('dual','protect')else 1
        m=v[:,:,idx].reshape(6,3,-1,n,v.shape[-1]).mean(3)
        info={'groups':len(idx)//n,'path':[]}
        for s0 in m:
            by=[]
            for i,l in enumerate(s0):
                a,b,c,d,e,g,h=l[:,:7].T
                z=dict(driftGain=interval(a-b,a,.05/3),firstD=interval(c-d,c),relDrift=interval(a,c,root=True),sources={})
                if i==2:
                    z.update(localC=interval(a-e,a),localD=interval(c-g,c),feedback=interval(h,c,root=True),local_adv=interval(d-g,c))
                for j,name in enumerate(src):
                    energy,dot,leave=l[:,7+3*j:10+3*j].T
                    z['sources'][name]=dict(energy=interval(energy,a),projection=interval(dot,a),ablate=interval(leave-b,a))
                by.append(z)
            info['path'].append(by)
        r=info['path'][-1]
        print(tag,'C',np.round([k['driftGain'][0] for k in r],4),'D',np.round([k['firstD'][0]for k in r],4),'local',r[2]['localC'][0],r[2]['localD'][0])
        if late:
            sl=ranges({'order':1,'type':2}.get(tag,0))
            u=y.reshape(10,len(pp),2,15)[:,idx,:,sl]
            u-=u.mean(-1,keepdims=True)
            delta=u[:,:,0]-u[:,:,1];common=u.mean(2)
            def power(x):return (x**2).mean(-1).reshape(10,-1,n).mean(2)
            a=power(delta-delta[-1]);b=power(common-common[-1]);c=power(delta)
            info['tail']={}
            for k,name in enumerate(read(f/'meta.json')['arms']):
                info['tail'][name]=dict(rms=interval(a[k],np.ones_like(a[k]),.05/3,True),mse=ci(a[k]),relative=interval(a[k],c[-1],root=True),common=ci(b[k]))
            info['tail']['local_vs_first']=interval(a[6]-a[8],a[6])
            info['tail']['local_vs_second']=interval(a[7]-a[8],a[7])
            print(tag,info['tail']['noFeedback']['rms'])
        out[tag]=info
    write(D/('summary.json' if late else 'early.json'),out)
if __name__=='__main__':run()
