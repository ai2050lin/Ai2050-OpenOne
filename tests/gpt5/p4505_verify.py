"""Rebuild outputs, labels, direct comparisons and donor identities without the analysis cube helpers."""
from p4505_base import *
import p4505_routing as ro,p4505_repair as rp,p4505_compare as cp,p4505_windows as win
import p4505_forecast as fc,p4505_alias as al,p4505_plain as pl,p4505_joint as jo
from p4496_verify import restore,eq,score0,color
from p4494_verify import bad
import p4505_report as report
def normalized(d):
    for mode in ['native','tail32']:
        y=np.load(d/'scores.npz')[mode][:,:,:11].astype(float)
        for label in ['ten','eleven']:
            yield mode+'_'+label,(color(y) if label=='ten' else y-y.mean(-1,keepdims=True))
def buckets(v,j):
    t=np.split(v,2)[j]
    x=t.reshape(85,2,2,2,-1)
    d=x[:,:,0]-x[:,:,1]
    return dict(single=t,double=d[:,0]-d[:,1],species=d)
def comparison():
    # N uses canonical opposite-species bank, early state and both pin pairs from the receiver.
    i=np.arange(N);n=0;r=read(cp.D/'conclusion.json')
    for label,v in normalized(rp.D):
        z=dict(normalized(sx.D))[label]
        for d,dose in [(0,'direct'),(2,'shared')]:
            a=z[:,d:d+2];t=z[i^2,d+24:d+26]-a
            for k,y in [('N',v[i^2,d+28:d+30]),('S',v[:,d+4:d+6])]:
                p=y-a
                for j,fr in enumerate(FRAMES):
                    ref=r[label+'_'+dose+'_'+fr][k]
                    eq(score0(np.split(t,2)[j],np.split(p,2)[j]),ref['both']['R'][0]);n+=1
                    u,w=[buckets(x[:,0]-x[:,1],j) for x in [t,p]]
                    for b in u:eq(score0(u[b],w[b]),ref[b]['R'][0]);n+=1
                    e=(u['single']-w['single']).reshape(85,2,2,2,-1)
                    eq(1.-np.sum((e[:,:,0]-e[:,:,1])**2)*.5/np.sum(e**2),ref['single']['commonFraction'][0]);n+=1
    tab=lines(cp.D)
    for b in r:
        if not b.endswith(('before','after')):continue
        sub=[v for v in tab if v['case'].startswith(b+'_')]
        need(len(sub)==N,'rows')
        for k in ['N','S']:
            z=r[b]['all'][k]
            eq([sum(v[k]!=v['C'] for v in sub),sum(v['old'+k]!=v['C'] for v in sub),z['old']-z['fixed']+z['new']],[z['bad'],z['old'],z['bad']]);n+=3
    return n
def windows():
    r=read(win.D/'conclusion.json');n=0
    for key,y in normalized(win.D):
        a=y[np.arange(N)^2];x=a[:,::2]-a[:,1::2]
        for j,fr in enumerate(FRAMES):
            t=buckets(x[:,15]-x[:,0],j)
            for ix,name in win.KEYS.items():
                p=buckets(x[:,ix]-x[:,0],j)
                for k in ['single','double']:
                    eq(score0(t[k],p[k]),r[key+'_'+fr+'_'+k][name]['R'][0]);n+=1
    return n
def alias():
    r=read(al.D/'conclusion.json');n=0;i=np.arange(N)
    for key,y in normalized(al.D):
        x=y[:,::2]-y[:,1::2]
        for j,fr in enumerate(FRAMES):
            for k,name in enumerate(al.NAMES[1:],1):
                t=r[key+'_'+fr][name]
                p=x[i^(1 if name.startswith('N') else 0),k]
                b=x[i^(3 if name.startswith('N') else 0),k+8]
                scores=[]
                for z in [p,b]:
                    rows=np.split(z-x[:,0],2)[j].reshape(85,8,-1)
                    scores.append(np.linalg.norm(rows[:,:4]-rows[:,4:],axis=2))
                eq(((scores[0]<scores[1]).all(1)).sum(),t['matched']);n+=1
                for s in ['species','double']:
                    eq(score0(buckets(x[:,0],j)[s],buckets(p,j)[s]),t[s]['R'][0]);n+=1
    return n
def plain():
    r=read(report.D/'conclusion.json')['plain'];n=0;i=np.arange(N)
    for key,y in normalized(pl.D):
        for m,label in enumerate(['pinned','free']):
            x=y[:,m::2];a=x[:,0]
            for j,fr in enumerate(FRAMES):
                t=buckets(a[i^2]-a,j)
                for k,name in enumerate(['N','S','C','NV','NK','early','late']):
                    arm=[5,6,7,8,13,14,15][k]
                    y0=x[i^(0 if name=='S' else 2),arm]
                    p=buckets(y0-a,j)
                    for b in ['single','double']:
                        z=r[key+'_'+fr+'_'+b][name]
                        eq(score0(t[b],p[b]),z['R' if m else 'pinned'][0]);n+=1
    return n
def forecast():
    q=fc.design()[1];f=fam(q);n=0
    z=np.load(fc.D/'predictions.npz')
    for m in ['native','tail32']:
        j=np.arange(N)^2
        t=np.load(sx.D/'scores.npz')[m][j,24:26,:11].astype(float)
        a=np.load(rp.D/'scores.npz')[m][j,28:30,:11].astype(float)
        y=(t-a).reshape(2,85,2,2,2,2,11).mean(3)
        y-=y.mean(-1,keepdims=True)
        p=z[m][0].reshape(2,85,2,2,2,2,11)[:,:,:,0]
        for k in range(85):eq(p[:,k],y[:,f!=f[k]].mean(1));n+=1
    return n
def joint():
    r=read(report.D/'conclusion.json');rows=lines(report.D);n=0
    for mode,kind,values in jo.data():
        key=mode+'_'+kind
        if mode!='unit':
            sub=[a for a in rows if a['case'].startswith(key+'_')]
            eq([len(sub),sum(a['sum']!=a['C'] for a in sub)],[N,r[key]['miss']]);n+=2
        a,x,y,c=values
        for name,fn in ([('unit',lambda x:x)] if mode=='unit' else [('ten',color),('eleven',center)]):
            for j,fr in enumerate(FRAMES):
                ref=buckets(fn(c)-fn(a),j);err=buckets(fn(x)+fn(y)-fn(c)-fn(a),j)
                for k in ['single','double']:
                    eq(1.-np.sum(err[k]**2)/np.sum(ref[k]**2),r[key][name+'_'+fr+'_'+k]['R'][0]);n+=1
    return n
@threadpool_limits.wrap(limits=3)
def main():
    wide.disk(BASE);print(parent.now(),'start',flush=True)
    prior05();z={}
    for mod in [ro,rp,cp,win,fc,al,pl,jo,report]:
        if mod==pl:
            v=bad(mod,jo.PAR,'design is not a file')
            m=read(pl.D/'runtime.json')
            need(m['plan']==file_sha(pl.ROOT/'plan.json') and m['receipt']==v['receipt'],'plain runtime')
        elif mod==jo:v=bad(mod,report.PAR,'fields not in fieldnames')
        else:v=restore(mod)
        z[mod.ROOT.name]=v
    for m,p in [(rp,ro),(cp,rp),(win,rp),(fc,cp),(al,rp),(pl,win),(jo,pl),(report,jo)]:
        a=z[p.ROOT.name];b=z[m.ROOT.name];need(a['index']==m.PAR and a['end']<=b['start'],'dependency')
    for a,b in [('repair','windows'),('windows','alias'),('alias','plain')]:
        need(z[a]['end']<=z[b]['start'],'serial')
    print(parent.now(),'independent calculations',flush=True)
    need(jo.SUB==z['compare']['index'],'joint previous')
    counts=dict(compare=comparison(),windows=windows(),alias=alias(),plain=plain(),forecast=forecast(),joint=joint())
    out=dict(script=file_sha(HERE/'p4505_verify.py'),previous=REF05,stages=z,counts=counts,
             bytes=sum(x['bytes'] for x in z.values()),scope='same host exposed audit. No upload or registration')
    target=BASE/'audit.json'
    if not target.exists():save(target,out)
    need(read(target)==out,'audit');print(parent.now(),counts,out['bytes'],file_sha(target))
if __name__=='__main__':main()
