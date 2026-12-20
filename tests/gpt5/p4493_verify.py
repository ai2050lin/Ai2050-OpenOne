"""Same-node P4493 verification from locked scores, different contrast and ranking implementation."""
from p4493_base import *
import p4493_predict as pred,p4493_trace as tr,p4493_trial as trial,p4493_cells as cells
import p4473_verify as audit
def near(x,y):
    need(np.allclose(x,y,rtol=1e-6,atol=1e-8),'equation')
def col(x):
    a=x[...,:11].astype(float)
    return a-a.sum(-1,keepdims=True)/11
def metric(x,k):
    x=np.concatenate([x[:,:9],x[:,10:]],1)
    x=x-x.sum(1,keepdims=True)/10
    if k=='record':return x
    v=x[np.arange(len(x))%8<4]-x[np.arange(len(x))%8>=4]
    if k=='part':return v
    return v[np.arange(len(v))%4<2]-v[np.arange(len(v))%4>=2]
def pow2(x):return np.sum(x*x)
def R(x,y):return 1-pow2(x-y)/pow2(x)
def P(x,y):return np.sum(x*y)/pow2(x)
def checkvotes(mod,q):
    votes=audit.decisions(np.load(mod.D/'scores.npz')['native'],q)
    for i,t in enumerate(lines(mod.D)):
        need(t['case']==q['cases'][DEV+i]['case_id'] and list(votes[i])==[t[k] for k in mod.ARMS],'vote')
    return int(votes.size)
def checkrank():
    a=np.load(tr.D/'ranking.npz')
    dz=audit.bits(np.load(tr.D/'dz.npy')[:DEV]).astype(float)
    rms=np.sqrt(np.mean(dz*dz,0))
    error=float(np.linalg.norm(rms-a['rms'])/np.linalg.norm(a['rms']))
    need(error<.005,'rms')
    rank=np.linalg.norm(a['C'].astype(float),axis=0)*a['rms']
    order=sorted((i for i in range(len(rank)) if i!=9998),key=lambda j:-rank[j])
    need(order[:64]==a['ids'][0].tolist() and order[:6]==cells.SEL,'ranking')
    return error

def checkdose():
    out={}
    for mode,prefix,suff in [('native','at',''),('tail32','fp','32')]:
        a=np.load(cells.D/('unit'+suff+'.npy'))
        for j in range(6):
            # Each paired intervention differs on exactly the intended subset, as far as the six saved columns can show.
            keep=a[:,0].copy()
            keep[:,j]=a[:,2,j]
            drop=a[:,2].copy()
            drop[:,j]=a[:,0,j]
            need(np.array_equal(a[:,5+j],keep) and np.array_equal(a[:,11+j],drop),'individual units')
        dose=np.stack([np.load(trial.D/f'{prefix}{l}.npy') for l in range(28,40)]).astype(float)
        pair=dose[:,:,[1,9]]
        need(np.isfinite(pair).all(),'dose')
        nonzero=pair[:,:,0,1]>0
        ratio=pair[:,:,1,1][nonzero]/pair[:,:,0,1][nonzero]
        out[mode]=dict(positive=int(nonzero.sum()),rows=int(nonzero.size),
            actual_over_self_p05_p50_p95=np.quantile(ratio,[.05,.5,.95]).tolist(),
            requested_relative=float(np.linalg.norm(pair[:,:,0,0]-pair[:,:,1,0])/np.linalg.norm(pair[:,:,0,0])))
    return out
def checkmath():
    reports=[read(mod.D/'conclusion.json') for mod in [pred,tr,trial,cells]]
    rp,rt,ra,rb=reports
    tangent=np.load(tr.D/'locked.npz')['p'].astype(float)
    fit=np.load(pred.D/'fit.npz')['x34']
    gradient=np.load(cells.D/'gradient.npy').astype(float)
    n=0
    def sign(v):return np.where(np.abs(v)<1e-12,0,np.sign(v))
    def gap(z):return ((z[:,2]-z[:,0])**2-(z[:,1]-z[:,0])**2).sum(1)
    for mode in MODES:
        y,a,c,v=[col(np.load(mod.D/'scores.npz')[mode]) for mod in (link,trial,cells,fac)]
        win=.5+.5*sign(gap(v[:,[2,18,20]]))*sign(gap(gradient[:,1:4]))
        for i,frame in enumerate(FRAMES):
            sl=rowslice(i)
            near(win[sl].mean(),rb[mode][frame]['wins']['gradient'][0]);n+=1
            for key in ('record','part','interaction'):
                def fn(z):return metric(z[sl],key)
                for k,x,p in [('remaining',y[:,13]-y[:,6],tangent[:,10]),
                              ('nonname',y[:,17]-y[:,2],tangent[:,0]-tangent[:,1])]:
                    near(R(fn(x),fn(p)),rt[k][mode][frame][k][key]['R'][0])
                    near(R(fn(x),fn(fit[:,pred.sl(k,mode)])),rp[k][mode][frame]['x34'][key]['simple'][0])
                    n+=2
                ref=fn(a[:,3]-a[:,4])
                pos=fn(a[:,12]-a[:,2])
                t0=ra[mode][frame][key]
                near(P(ref,fn(a[:,3]-a[:,5])),t0['rescue']['colour'][0])
                near(P(ref,fn(a[:,10]-a[:,4])),t0['rescue']['delete'][0])
                near(P(pos,fn(a[:,13]-a[:,2])),t0['positions']['noS'][0])
                near(P(pos,fn(a[:,13]-a[:,21])),t0['margin'][0])
                n+=4
                for j,u in enumerate(cells.SEL):
                    r=rb[mode][frame][str(u)][key]
                    near(P(ref,fn(c[:,3]-c[:,5+j])),r['rescue'][0])
                    near(P(ref,fn(c[:,11+j]-c[:,4])),r['deletion'][0])
                    near(P(ref,fn(c[:,17+j]-c[:,5+j])),r['excess'][0])
                    n+=3
    return n
# Keep the original scorer's thread settings, including the default BLAS reduction for cells.
def main():
    disk(BASE);prior93()
    stages={}
    for mod in [pred,tr,trial,cells]:
        key=mod.ROOT.name
        stages[key]=audit.stage(mod)
        _,q,s=mod.design()
        need(s==read(mod.D/'selection.json'),'settings')
        rep,tab,summary=mod.score(q,s,False)
        need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'replay '+key)
        src.write_csv(mod.D/'cases.csv',tab);src.write_csv(mod.D/'pairs.csv',summary)
    for prev,mod in [(pred,tr),(tr,trial),(trial,cells)]:
        x=stages[prev.ROOT.name]
        need(x['index']==mod.PAR and x['end']<stages[mod.ROOT.name]['start'],'lineage')
    counts=dict(trial_choices=checkvotes(trial,q),cell_choices=checkvotes(cells,q),
                ranking_rms_error=checkrank(),equations=checkmath(),dose=checkdose())
    out=dict(stages=stages,previous=REF93,script=file_sha(HERE/'p4493_verify.py'),counts=counts,
         bytes=sum(d['bytes'] for d in stages.values()),scope='same node only, no central registration')
    dest=BASE/'audit.json'
    if not dest.exists():save(dest,out)
    need(read(dest)==out,'manifest')
    print(parent.now(),counts,out['bytes'],file_sha(dest))
if __name__=='__main__':main()
