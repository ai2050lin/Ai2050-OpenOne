"""Read back signed direction, leave-family selection, paired decision and robustness statistics."""
import p4474_verify as v
import p4474_genus as g
import p4474_recover as recovery
from p4474_genus import (ad,r,f,m,np,BASE,late,unit,bias,k,LS,read,save,need,src,file_sha,lines,HERE,b,
    natural,floats,check_write,parent,threadpool_limits)
def gate():
    _,q,s=ad.design();rows=q['cases'];fit,own,ids,yes=ad.material(q,s)
    results=read(ad.D/'conclusion.json')
    a=np.load(ad.D/'similarities.npz')
    x=v.v.bits(natural(rows,33)[:,3]).astype(float)
    x-=x[fit].mean(0)
    x/=np.linalg.norm(x,axis=1)[:,None]
    need(np.max(abs(x[np.r_[own[ids],ids]]@x.T-a['hs33']))<1e-9,'hs33')
    for tag,block in a.items():
        u,w=np.split(block,2)
        for label,z in [(tag,u),(tag+'-both',np.maximum(u,w))]:
            cut=sorted(float(max(z[i,fit&~yes[i]])) for i in range(51))[48]
            flags=[];order=[]
            for i in range(51,len(ids)):
                flags.append(np.array_equal(z[i]>cut,yes[i]))
                order.append(min(z[i,yes[i]])>max(z[i,~yes[i]]))
            joint=lambda y:sum(a0 and b0 for a0,b0 in zip(y[:80:2],y[1:80:2]))
            reported=results[label]
            need(cut==reported['cutoff'] and joint(flags)==reported['paired'] and joint(order)==reported['bound']
              and sum(flags)==reported['correct'] and sum(order)==reported['possible'],'gate')
    return 2*len(a.files)
def robust():
    _,q,s=r.design();rows=q['cases'];rr=read(ad.D/'robust.json')
    x=np.load(r.D/'scores.npy')[:,:,:11].astype(float)
    for name,pred in [('genus',True),('other',False)]:
        for label,omit in [('whole',False),('noWhiteOrWinner',True)]:
            for kind in ['A','M','AM','energy']:
                e=[]
                for i,y in enumerate(rows):
                    if (y['genus']==rows[i^2]['genus'])!=pred:continue
                    take=[j for j in range(11) if not omit or j not in {9,y['gold']}]
                    err=x[i,[r.ARMS.index(kind+'_'+w) for w in ('mid','alias','wrong')]][:,take]-x[i,0,take]
                    e.append(err.var(1)*len(take))
                err=np.array(e).reshape(-1,4,3).sum(1);p0,p1,p2=err.T
                data=rr[kind+'_'+label+'_'+name]
                need(abs((1-p1.sum()/p0.sum())-data['R'])<1e-9 and sum(p1<p0)==data['better'] and sum(p1<p2)==data['sign'],'subgroup')
def control():
    _,q,s=g.design();rows=q['cases'];n=len(rows)//8
    need(len(set(x['taxon'] for x in rows))==4*n,'distinct species')
    pred,gap=v.v.scorecheck(recovery,q)
    prev=late.design()[1]['cases'];use=read(g.D/'folds.json')
    for u,block in enumerate(s['blocks']):
        group=rows[u*8:(u+1)*8];omit=set(x['family'] for x in group)
        need(len({x['gold'] for x in group})==1 and
             len({x['genus'] for x in group})==2 and
             all(group[i]['genus']==group[i^2]['genus']!=group[i^4]['genus'] for i in range(8)),'peers')
        need(not any(k.p.toks(x)&k.p.toks(y) for x in group[::2] for y in group[1::2]),'cross tokens')
        need(use[u]==[j for j in range(40) if not omit&set(x['family'] for x in prev[j*4:j*4+4])],'holdouts')
    raw=np.load(recovery.D/'scores.npy')[:,:,:11].astype(float)
    rep=read(recovery.D/'conclusion.json')
    for name,measure in [('hue',11*np.var(raw-raw[:,0:1],axis=2)),('gap',(gap-gap[:,:1])**2),
               ('z',(v.v.bits(np.load(g.D/'units.npy')).astype(float)-v.v.bits(np.load(g.D/'units.npy'))[:,0:1])**2)]:
        for tag in ['within','outside']:
            groups=['within'] if tag=='within' else ['across','cross2']
            for mode in g.MODES[1:]:
                def total(method):return sum(measure[:,g.ARMS.index(group+'_'+method)].sum() for group in groups)
                need(abs(1-total(mode)/total('mid')-rep[name][tag][mode][0])<1e-8,'control')
    return int(pred.size)
@threadpool_limits.wrap(limits=3)
def verify():
    check_write(BASE,2**20)
    receipt=read(BASE/'verification.json')
    need(file_sha(BASE/'verification.json')==ad.REF and file_sha(HERE/'p4474_verify.py')==receipt['code'],'earlier')
    for mod in (r,f,m):
        item=receipt['stages'][mod.ROOT.name]
        need(item['index']==file_sha(mod.D/'index.json') and item['receipt']==file_sha(mod.PF) and
            read(mod.D/'index.json')['files']==src.inventory(mod.D),'inventory')
    extra={mod.ROOT.name:v.v.stage(mod) for mod in [ad,recovery]}
    recovery.prior()
    ix=read(g.D/'index.json');pf=read(g.PF)
    need(ix['state']=='failed' and not (g.D/'scores.npy').exists() and not (g.D/'last40.npy').exists(),'failed')
    extra['genus']=dict(receipt=file_sha(g.PF),preflight=pf['preflight_id'],plan=pf['plan_sha256'],
        matches=len(pf['matches']),historical=len(pf['historical_matches']),index=file_sha(g.D/'index.json'),
        state='failed',start=ix['start'],end=ix['end'],bytes=sum(x.stat().st_size for x in g.ROOT.rglob('*') if x.is_file()))
    count=gate();robust();rows=control()
    rep=dict(parent=ad.REF,code=file_sha(HERE/'p4474_verify_control.py'),local_only=True,
      thresholds=count,additional_decisions=rows,stages=extra,bytes=receipt['bytes']+sum(x['bytes'] for x in extra.values()))
    target=BASE/'completion.json'
    if not target.exists():save(target,rep)
    need(read(target)==rep,'readback')
    print(rep['bytes'],file_sha(target))
if __name__=='__main__':verify()
