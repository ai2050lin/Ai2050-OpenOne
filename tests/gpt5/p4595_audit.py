"""Local numerical audit, no second-node claim. Separate diagnostic actual states."""
import p4595_generate as reg
from p4595_geometry import *
import contextlib,io
def verify_numeric():
    rows,cc,a,b0,kind,fg,fr,z,p=read()
    panel=jsonread(D/'panel.json')
    train=validate95('dev1')
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    cases={};oldset=set()
    for mode,path in [('dev',train),('test',D/'test1/local')]:
        rr,ct=read95(mode)
        fams={r['family']for r in rr};names={r['id']for r in rr}
        need(not oldset.intersection(fams|names),'samples overlap')
        oldset.update(fams|names)
        for r in rr:need(tk.encode(r['text']).ids==r['ids'] and r['end']==len(r['ids'])-7,'tokens')
        u=np.load(path/'trace.npz')
        need(all(np.isfinite(u[v]).all()for v in u.files),'finite')
        half=len(ct)//2
        for i,j in zip(ct[:half],ct[half:]):
            for k in 'ab':
                x0,x1=rr[i[k]],rr[j[k]]
                need(x0['id']==x1['id'] and x0['form']==x1['form'] and x0['frame']==0 and x1['frame']==1 and x0['ids'][:-7]==x1['ids'][:-7],'alignment')
                need(i['kind']==j['kind'],'condition')
            if i['kind']=='wrong':
                x0,x1=rr[i['a']],rr[i['b']]
                need(x0['id']!=x1['id'] and x0['genus']==x1['genus'] and x0['gold']==x1['gold'],'wrong donor')
        controls=np.array([[j['a'],j['b']] for j in ct])
        err=float(abs(u['full'][controls]-u['y40'][:,[0,3]]).max())
        need(err<.0003 and u['rec'].max()<.0002 and u['doses'].max()<.001,'numeric')
        need((u['mass']>=0).all()and(u['mass']<=1.00001).all(),'mass')
        cases[mode]=dict(rows=len(rr),species=len(names),families=len(fams),n=len(ct),arms=11*len(ct),overlap=panel[mode]['overlap'],dose=float(u['doses'].max()),score=err,replay=float(u['rec'].max()))
    o=jsonread(D/'scores.json')
    mask0=(fr==1)&(kind=='color')
    actual=z['y40'][mask0,:4].astype(float);actual-=actual.mean(-1,keepdims=True)
    def family(x):
        return float(np.mean([np.mean(x[fg[mask0]==f]) for f in set(fg[mask0])]))
    vals=[]
    for mode in range(5):
        est=p[f'H{mode}_40'][mask0,:4]
        v=family((est-actual)**2)
        need(abs(o['main']['main'][mode]['mse']-v)<1.e-10,'score')
        vals.append(v)
    cond=jsonread(D/'conditional.json')['model']
    need(cond==fit(),'refit')
    w0=cond['40']['w']
    err1=(1-w0)*actual[:,[0,3]]+w0*actual[:,[3,0]]-actual[:,[1,2]]
    need(abs(family(err1**2)-jsonread(D/'conditional-score.json')['main']['40']['mse'])<1e-10,'conditional')
    print('cases',cases,flush=True)
    return train,z,p,mask0,fg,cases
def downstream(train,obs,cache,replace):
    # A real joint downstream observation can itself contain a mixed term.
    # Refit only H4 here so additive controls stay strictly input-only.
    rr,cc=read95('dev');_,held=read95('test')
    n=len(rr);k=len(cc);tr=np.load(train/'trace.npz')
    X,U=[reg.scale(v,n)for v in cache[0][1]]
    a,b=[np.array([v[ch]for v in cc]+[n+v[ch]for v in held])for ch in 'ab']
    idx=np.arange(k*9).reshape(k,9)[:,:4].ravel()
    def mix(x,p):
        u=np.array(p[:9])[None,:,None]
        return ((1-u)*x[a,None]+u*x[b,None]).reshape(len(a)*9,-1)
    def branch(base,tag,steps):
        res={};x=base
        for l in steps:
            h,_=reg.ridge(x,center(tr[tag+str(l)]).reshape(n,-1),slice(n))
            res[l]=reg.scale(h,n)
            x=np.hstack((base,.25*res[l]))
        return res
    M=branch(X,'m',[8,20,26,32]);Q=branch(U,'q',[8,20])
    x=mix(U,q95);v=mix(U,m95);h=mix(Q[20],q95)
    prev=None
    for l,t in [(20,26),(26,32),(32,40)]:
        m=mix(M[l],m95)
        design=[x,.25*h,v,.25*m]
        r=h.reshape(-1,7,11).mean(1)
        if prev is not None:
            r=reg.scale(prev,k*9);design.append(.3*r)
        joint=np.hstack([r*m,(r-m)**2,(x[:,:48]-v[:,:48])**2])
        design.append(.12*reg.scale(joint,k*9))
        name='y'+str(t)
        prev,_=reg.ridge(np.hstack(design),center(tr[name][:,:4]).reshape(-1,11),idx)
        if replace==name:prev[k*9:]=center(obs[name][:,:9]).reshape(-1,11)
    return prev[k*9:].reshape(len(held),9,11)
def diagnostics():
    train,z,p,msk,fg,records=verify_numeric()
    g=Family(fg[msk])
    features0=reg.features
    cached=[]
    def once(*args):
        if not cached:cached.append(features0(*args))
        return cached[0]
    reg.features=once
    report={}
    for replace in (None,'q20','m20','source','y26','y32'):
        if replace in ('y26','y32'):
            out={'H4_40':downstream(train,z,cached,replace)}
        else:
            with contextlib.redirect_stdout(io.StringIO()):out,cnt,tr=build(train,z,replace)
        if replace is None:
            need(set(out)==set(p.files),'keys')
            delta=max(float(abs(out[k]-p[k]).max()) for k in out)
            need(delta<1.e-7,'seal replay')
            need(abs(downstream(train,z,cached,None)-p['H4_40']).max()<1e-7,'H4 replication')
            records['refitMax']=delta
        pred=out['H4_40'][msk,:4];obs=center(z['y40'][msk,:4])
        report[str(replace)]=dict(mse=g.avg(mse(pred-obs)),interMSE=g.avg(mse(inter(pred)-inter(obs))))
        print(replace,report[str(replace)],flush=True)
    reg.features=features0
    save(D/'audit.json',dict(replay=records,diagnostic=report))
def manifest():
    verify_numeric()
    paths=sorted(p for p in D.rglob('*') if p.is_file() and p!=D/'final.json')
    paths+=sorted(Path(__file__).parent.glob('p4595_*.py'))
    names={v.resolve().relative_to(ROOT).as_posix():sha(v)for v in paths}
    if (D/'final.json').exists():need(names==jsonread(D/'final.json')['files'],'manifest drift')
    else:save(D/'final.json',dict(phase=4595,parent=PRE93,files=names,offline=True,time=clock()))
    print('manifest',len(names),sha(D/'final.json'))
if __name__=='__main__':
    if sys.argv[-1]=='final':manifest()
    else:diagnostics()
