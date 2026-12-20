"""P4488 independent arithmetic and same-node local validation. Superseded stages stay inventoried."""
from p4488_common import *
import p4473_verify as audit
import p4488_single as stop,p4488_record as rec,p4488_predict as oldp,p4488_aligned as pre
import p4488_reference as ref,p4488_read as oldread,p4488_factor as ft,p4488_anchor as anchor
def equivalent(a,b):
    need(np.allclose(a,b,rtol=1e-8,atol=1e-9),'arithmetic')
def verify(mod):
    s=audit.stage(mod)
    if mod in [oldp,oldread]:
        s.update(use='superseded',replacement='aligned' if mod==oldp else 'factor')
        return s
    plan,q,settings=mod.design()
    need(settings==read(mod.D/'selection.json'),'settings')
    result,table,stats=mod.score(q,settings,False)
    need(read(mod.D/'conclusion.json')==result and lines(mod.D)==table,'readback '+mod.ROOT.name)
    src.write_csv(mod.D/'cases.csv',table);src.write_csv(mod.D/'pairs.csv',stats)
    return s
def interaction(x):
    y=x[::8]+x[6::8]-x[2::8]-x[4::8]
    z=x[1::8]+x[7::8]-x[3::8]-x[5::8]
    return np.concatenate([y,z],-1)
def agreement(x,y):
    return 1-((x-y)**2).sum()/(x*x).sum()
@threadpool_limits.wrap(limits=3)
def main():
    disk(BASE);anchor.prior()
    stopped_pf=read(stop.PF)
    need(not stop.D.exists() and digest(stop.design()[0])==stopped_pf['plan_sha256']==digest(read(stop.ROOT/'plan.json'))
      and read(stop.ROOT/'stop.json')['receipt']==file_sha(stop.PF),'stop')
    stages={m.ROOT.name:verify(m) for m in [rec,oldp,pre,oldread,ref,ft,anchor]}
    need(stages['record']['end']<stages['read']['start'] and stages['read']['end']<stages['factor']['start'],'serial')
    _,q,_=rec.design();scores=np.load(rec.D/'scores.npy');x=np.load(ft.D/'scores.npy')
    count=0
    for mod,raw,start in [(rec,scores,0),(ft,x,DEV)]:
        v=audit.decisions(raw,q);count+=v.size
        for i,r in enumerate(lines(mod.D)):
            need(r['case']==q['cases'][i+start]['case_id'] and list(v[i])==[r[k] for k in mod.ARMS],'votes')
    def centered(raw):
        z=raw[...,:11].astype(float);return z-z.mean(-1,keepdims=True)
    corrected=read(pre.D/'conclusion.json');old=read(oldp.D/'conclusion.json')
    for k in corrected:
        for key,v in corrected[k].get('methods',corrected[k]).items():
            if key!='mean15':need(old[k].get('methods',old[k])[key]==v,'stable features')
    R=read(rec.D/'conclusion.json');U=read(ft.D/'conclusion.json');T=read(anchor.D/'conclusion.json')
    pred=np.load(anchor.D/'oof.npz')
    for i,name in enumerate(['card','profile']):
        ix=slice(i*HOLD,i*HOLD+HOLD)
        m=centered(scores[DEV:][ix])
        z=m[:,2]-m[:,0];y=m[:,3]-m[:,0]
        equivalent(agreement(z,y),R[name]['record']['single']['zero']['R'][0])
        equivalent(agreement(interaction(z),interaction(y)),R[name]['interaction']['single']['zero']['R'][0])
        raw=centered(x[ix]);a=interaction(raw[:,0])
        for j,k in enumerate(ft.ARMS):
            equivalent(1-(interaction(raw[:,j])*a).sum()/(a*a).sum(),U[name]['logit']['loss'][k][0])
        a=raw[:,0]-raw[:,ft.idx('v')]
        for k in pre.MODE:
            p=pred[k][ix]
            equivalent(agreement(a,p),T[name]['single']['tests'][k]['simple'][0])
            equivalent(agreement(interaction(a),interaction(p)),T[name]['interaction']['tests'][k]['simple'][0])
        for z in ['logit','mixed','a','u']:
            d=U[name][z];equivalent(sum(k[0] for k in d['shapley'].values()),d['loss']['mwv'][0])
    n=sum(s['bytes'] for s in stages.values())+sum(p.stat().st_size for p in stop.ROOT.iterdir() if p.is_file())
    data=dict(reference=REF,stages=stages,bytes=n,decisions=count,script=file_sha(HERE/'p4488_verify.py'),
              stopped=dict(receipt=stopped_pf['preflight_id'],plan=stopped_pf['plan_sha256'],reason=file_sha(stop.ROOT/'stop.json')),
              scope='local arithmetic, no independent node')
    dest=BASE/'audit.json'
    if not dest.exists():save(dest,data)
    need(data==read(dest),'final')
    print(n,count,file_sha(dest))
if __name__=='__main__':main()
