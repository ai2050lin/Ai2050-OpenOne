"""Technical replay on this machine. Direct recomputation of a subset of estimands."""
import p4485_risk as risk
import p4473_verify as audit,p4485_forecast as fc,p4485_read as rd,p4485_span as sp,p4485_cross as cr
from p4485_forecast import np,need,read,save,file_sha,digest,src,lines,BASE,HERE,check_write,f64,flow,threadpool_limits
def independent():
    count=0;data={};counts={}
    for mod in [rd,sp,cr]:
        q=read(mod.D/'questions.json');rows=q['cases']
        raw=np.load(mod.D/'scores.npy')
        pick=audit.decisions(raw,q)
        need(pick.tolist()==[v['color'] for v in lines(mod.D)],'decisions')
        count+=pick.size;counts[mod.ROOT.name]=pick.size
        x=raw[...,:11].astype(float);x-=x.mean(-1,keepdims=True)
        data[mod]=x
        need(len(set(v['case_id'] for v in rows))==len(rows),'distinct')
        for i,u in enumerate(rows):
            alt=rows[i^1];false=rows[i^3]
            need(u['taxon']==alt['taxon']!=false['taxon'] and u['name']!=alt['name']==false['name']
              and u['genus']==false['genus'] and u['field']==false['field'],'identity')
    s=read(sp.D/'conclusion.json')['color']
    r=read(rd.D/'conclusion.json')
    c=read(cr.D/'conclusion.json')
    def proj(x,y):return float(np.sum(x*y)/np.sum(y*y))
    def eq(x,y):need(abs(x-y)<1e-10,'contrast')
    def diff(x):
        ids=np.flatnonzero(np.arange(len(x))%4<2)
        return x[ids]-x[ids+2]
    d=diff(data[sp]);loss=d[:,0]-d[:,sp.loc('all')]
    eq(proj(loss,d[:,0]),s['all']['loss'][0])
    for k in sp.OPS:eq(proj(d[:,sp.loc('all',k)]-d[:,sp.loc('all')],loss),s['all']['restore'][k][0])
    eq(1-proj(d[:,2]-d[:,sp.loc('all','off')],loss),s['all']['interaction'][0])
    x=data[rd];v=diff(x[:340])-diff(x[340:]);goal=-2*v[:,0]
    for j,k in enumerate(rd.ARMS):eq(proj(v[:,j]-v[:,0],goal),r['color']['I'][k][0])
    eq(sum(t[0] for t in r['color']['allocation'].values()),r['color']['I']['cmo'][0])
    err={}
    for l in [28,30]:
        d=np.load(rd.D/f'block{l}.npz')
        h=f64(np.load(fc.pr.D/'main_raw.npz')[str(l)][:680])
        a=d['mass'].astype(float);mix=a*d['c']+(1-a)*d['outside']
        err[str(l)]=float(np.linalg.norm(h-mix)/np.linalg.norm(h))
        need(abs(err[str(l)]-d['err'][0])<1e-6,'head replay')
    def forecast(a,b,expected):
        u=diff(a);v=diff(b)
        eq(1-np.sum((u-v)**2)/np.sum(u**2),expected['R'][0])
        w=diff(b[np.arange(len(b))^1])
        eq(1-np.sum((u-w)**2)/np.sum(u**2),expected['simple'][0])
    old=np.load(flow.D/'scores.npy').astype(float)
    z=old[:,fc.gpu.ARMS.index('N'),:11]-old[:,0,:11];z-=z.mean(1,keepdims=True)
    forecast(x[:,rd.idx('all')]-x[:,0],z,r['transfer']['tests']['all']['species'])
    x=data[cr]
    for name,i,j in [('different',0,376),('same',376,1056)]:
        y=x[i:j];source=x[1056+i:1056+j]
        forecast(y[:,2]-y[:,0],source[:,2]-source[:,0],c[name]['forecast'])
        dy=diff(y);lost=dy[:,0]-dy[:,3]
        for k,t in enumerate(cr.ARMS):eq(proj(dy[:,k]-dy[:,3],lost),c[name]['species'][t][0])
        for good,bad in [('same','neighbor'),('alias','false')]:
            eq(proj(dy[:,cr.idx(good)]-dy[:,cr.idx(bad)],lost),c[name][good]['net'][0])
    return dict(decisions=count,counts=counts,reconstruction=err)

@threadpool_limits.wrap(limits=3)
def main():
    check_write(BASE,2**20)
    stats={}
    for mod in [fc,rd,sp,cr,risk]:
        key=mod.ROOT.name;st=audit.stage(mod)
        if stats:need(list(stats.values())[-1]['end']<st['start'],'order')
        stats[key]=st
        _,q,s=mod.design()
        rep,tab,summary=mod.score(q,s,False)
        need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'replay '+key)
        if summary:src.write_csv(mod.D/'pairs.csv',summary)
        if mod==fc:
            mod.prior()
            a=np.load(mod.D/'locked.npz')
            for k,v in mod.compute(q).items():need(np.allclose(a[k],v,atol=1e-10,rtol=1e-10),'lock '+k)
    out=dict(stages=stats,code=file_sha(HERE/'p4485_verify.py'),previous=fc.REF,
        bytes=sum(v['bytes'] for v in stats.values()),audit=independent())
    path=BASE/'verification.json'
    if not path.exists():save(path,out)
    need(read(path)==out,'complete')
    print('verified',file_sha(path))
if __name__=='__main__':main()
