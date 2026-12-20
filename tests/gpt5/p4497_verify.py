"""P4497. Reconstruct metrics from raw files after verifying run identities."""
from p4497_base import *
import p4497_identity as ident
import p4497_dense as de,p4497_transfer as tf,p4494_verify as av
import p4497_precision as pc,p4497_pool as pl,p4497_forecast as pred,p4497_native as nm
from p4496_verify import restore,eq,panels,color,score0,readout,raw
def part(x):return x[:,0]+x[:,6]-x[:,1]-x[:,2]
def precision():
    a=raw();r=read(pc.D/'conclusion.json');count=0
    x=np.load(pr.D/'estimate.npy').astype(float)
    for k,ops,pos in [('weight_value',['noW','noV','noAtt'],[1,2,6]),('gate_up',['noGate','noUp','noMLP'],[3,4,5])]:
        def diff(y):return y[:,0]+y[:,pos[2]]-y[:,pos[0]]-y[:,pos[1]]
        m=x[:,pr.idx('quadratic')]+x[:,pr.idx(ops[2])]-x[:,pr.idx(ops[0])]-x[:,pr.idx(ops[1])]
        v=diff(a['V']);d=readout(m)
        for fr,key,fn in panels():
            z=r[k][fr][key];y=fn(diff(a['native']));err=y-fn(d)
            eq(score0(fn(v),fn(m)),z['V'][0])
            for t in ['native','score32','tail32']:eq(score0(fn(diff(a[t])),fn(d)),z[t][0])
            eq(np.sum(err*(y-fn(diff(a['tail32']))))/np.sum(err**2),z['precision'][0])
            eq(z['tail32'][0]-z['native'][0],z['gain'][0])
            count+=6
    return count
def forecast():
    a=raw();r=read(de.D/'conclusion.json');count=0
    x=np.load(pred.D/'estimate.npy').astype(float)
    for k,i in [('joint',0)]:
        # NoW, NoV, NoAtt are the three conditions in each group.
        j=12 if i==0 else 16
        m=x[:,i]-x[:,j]-x[:,j+1]+x[:,j+2]
        for mode in ['V','native','tail32']:
            y=part(a[mode])
            d=m if mode=='V' else readout(m)
            for fr,key,fn in panels():
                eq(score0(fn(y),fn(d)),r[k][mode][fr][key]['R'][0]);count+=1
    with np.load(pred.D/'units.npz') as z:
        ids=z['ids']
        need(len(ids)==z['sizes'].sum() and ids.shape[1]==3073 and np.max(ids)<17408 and
             (ids[:,0]!=7112).all() and z['fixed'][0]==7112,'units')
        need(np.all(np.diff(np.sort(ids[:,1:2049],axis=1),axis=1)>0),'disjoint')
        need(np.all(np.diff(np.sort(ids[:,2049:],axis=1),axis=1)>0),'distinct')
        eq(z['stats'][:,0].mean()/1024,r['balance']['fraction'])
    return count+4
def native():
    with np.load(nm.D/'precision.npz') as z:
        a={k:color(z[k][:,2:]) for k in ['score32','tail32']}
    scores=np.load(nm.D/'scores.npy')
    a['native']=color(scores[:,2:])
    a['V']=np.concatenate([np.load(nm.D/f'd{x}.npy') for x in [28,30]],axis=-1).astype(float)
    q=np.load(pred.D/'estimate.npy').astype(float)
    r=read(nm.D/'conclusion.json')
    total=0
    for mode,raw0 in a.items():
        y=raw0[:,0]-raw0[:,9]
        for i,name in enumerate(nm.TEST[1:],1):
            x=raw0[:,i]-raw0[:,9] if i in [10,11] else raw0[:,0]-raw0[:,i]
            if i<12:
                delta=q[:,i]-q[:,0]
                d=delta if mode=='V' else readout(delta)
            for fr,k,fn in panels():
                z=r[mode][fr][k][name]
                eq(score0(fn(y),fn(x)),z['recovery']['R'][0])
                eq(np.sum(fn(x)**2)/np.sum(fn(y)**2),z['energy'][0])
                total+=2
                if i<12:
                    eq(score0(fn(raw0[:,i]-raw0[:,0]),fn(d)),z['prediction']['R'][0])
                    total+=1
    for k,row in zip([1281,1283,1285,1287],r['example']):
        need([row[name] for name in nm.TEST]==[b.HUES[v] for v in scores[k,2:,:11].argmax(1)],'tops')
    return total+4
def transfer():
    r=read(tf.D/'conclusion.json')
    x=np.load(tf.D/'estimate.npy').astype(float)
    prev=np.load(pr.D/'estimate.npy').astype(float)
    a=raw()
    count=0
    for i,k in enumerate(tf.METHODS):
        j=4*(i+1)
        if k!='hybrid':
            eq(rel(x[:,j],prev[:,pr.idx(k)]),r['replication'][k]);count+=1
        if not r['usable'][k]:continue
        m=x[:,j]+x[:,j-1]-x[:,j-2]-x[:,j-3]
        for mode in ['V','native','tail32']:
            v=part(a[mode]);p=m if mode=='V' else readout(m)
            for fr,key,fn in panels():
                eq(score0(fn(v),fn(p)),r[k][mode][fr][key]['R'][0]);count+=1
    return count
def pool():
    tab=lines(pl.D)
    def count(fn):return sum(1 for x in tab if fn(x))
    n=0
    for v in read(pl.D/'conclusion.json')['bounds']:
        def allow(x):
            if v['scope']!='all' and x['in96']:return False
            if v['scope']=='outside76to96' and x['priorFamily']:return False
            if v['grade']=='flower':return True
            if v['grade']=='both':return bool(x['fruit'])
            return x['different'] and (v['grade']!='two_fields' or min(x['nflower'],x['nfruit'])>=2)
        need(count(allow)==v['n'],'roster');n+=1
    return n
def identity():
    r=read(ident.D/'conclusion.json');rows=lines(ident.D);count=0
    for name,x,y in [('crossName','alias','falseAlias'),('sameName','frame','sibling')]:
        for k,rep in r[name].items():
            p=np.array([v[x+'_'+k] for v in rows]);s=np.array([v[y+'_'+k] for v in rows])
            wins=((p>s)*1.+(p==s)*.5).reshape(2,85,4)
            eq((wins.min((0,2))==1).sum(),rep['strict'])
            eq(wins.mean((1,2)),[rep[fr]['accuracy'][0] for fr in FRAMES]);count+=3
    return count
def main():
    disk(BASE);nm.prior()
    stages=dict(forecast=av.bad(pred,de.BAD,'parity'))
    for m in [pc,pl,de,nm,tf,ident]:stages[m.ROOT.name]=restore(m)
    for p,m in [(pc,pred),(pred,de),(de,nm),(de,tf),(nm,ident)]:
        a,c=stages[p.ROOT.name],stages[m.ROOT.name]
        need(a['end']<=c['start'] and (a['index']==m.PAR if m!=de else a['index']==de.BAD),'order')
    need(stages['pool']['index']==pred.POOL and stages['pool']['end']<=stages['forecast']['start'],'pool')
    need(stages['native']['end']<=stages['transfer']['start'],'serial')
    with threadpool_limits(limits=2):
        counts=dict(precision=precision(),pool=pool(),dense=forecast(),native=native(),transfer=transfer(),identity=identity())
    out=dict(script=file_sha(HERE/'p4497_verify.py'),stages=stages,counts=counts,previous=REF97,
        bytes=sum(v['bytes'] for v in stages.values()),scope='same node only, no registration or upload',
        failed_steps=dict(forecast='sparse error >.001; use dense only for first 15, plus separate transfer controls'))
    dest=BASE/'audit.json'
    if not dest.exists():save(dest,out)
    need(read(dest)==out,'manifest')
    print(parent.now(),counts,out['bytes'],file_sha(dest))
if __name__=='__main__':main()
