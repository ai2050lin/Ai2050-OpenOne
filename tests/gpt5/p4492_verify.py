"""Same-node independent equations on frozen raw scores. No claim of an independent model replication."""
from p4492_base import *
import p4492_path as path,p4492_predict as pred,p4492_stress as stress
import p4473_verify as audit,p4492_hue as hue,p4492_link as link
from itertools import permutations
def near(a,b0):
    need(np.allclose(a,b0,rtol=1e-7,atol=1e-8),'recheck')
def col(v):
    x=v[...,:11].astype(float)
    return x-x.sum(-1,keepdims=True)/11
def power(x):return (x*x).sum()
def rr(x,p):return 1-power(x-p)/power(x)
def P(x,p):return (x*p).sum()/power(x)
def part(x):return np.concatenate([x[i::8]-x[i+4::8] for i in range(4)],1)
def I(x):
    p=part(x)
    return p[:,:22]-p[:,22:]
def checkpath(mod,q):
    raw=np.load(mod.D/'scores.npz');r=read(mod.D/'conclusion.json')
    cat=audit.decisions(raw['native'],q)
    for i,t in enumerate(lines(mod.D)):
        need(q['cases'][i+DEV]['case_id']==t['case'] and list(cat[i])==[t[k] for k in path.ARMS],'decision')
    n=0
    for mode,v in raw.items():
        for j,name in enumerate(FRAMES):
            sl=rowslice(j);z=col(v[sl]);d=z[:,1,None,:]-z
            # Permutation expansion independent of combinatorial-weight implementation.
            for metric,fn in [('record',lambda x:x),('part',part),('interaction',I)]:
                report=r[mode][name][metric]
                effects=[fn(a) for a in d.swapaxes(0,1)]
                ref=effects[17]
                for k,a in zip(path.ARMS,effects):
                    near(1-P(ref,a),report['arms'][k]['loss'][0])
                    near(rr(ref,a),report['arms'][k]['R'][0])
                proj=np.array([P(ref,a) for a in effects[2:18]])
                shares=np.zeros(4)
                for order in permutations(range(4)):
                    mask=0
                    for bit in order:
                        shares[bit]+=(proj[mask+2**bit]-proj[mask])/24
                        mask+=2**bit
                near(proj[0],report['share']['skip'][0])
                for x,k in zip(shares,['att','gate','up','rest']):near(x,report['share'][k][0])
                near(proj[0]+sum(shares),1.)
                near(1-proj[9],report['tests']['middle'][0])
                near(P(ref,effects[19]-effects[18]),report['tests']['matched'][0])
                near(P(ref,effects[22]-effects[11]),report['tests']['restore'][0])
                n+=1
    return int(cat.size),n
def checkpred():
    a=np.load(fac.D/'scores.npz')
    x=np.load(pred.D/'pred.npz');s=np.load(stress.D/'fixed.npz');don=np.load(stress.D/'donor.npz')
    r=read(pred.D/'conclusion.json');v=read(stress.D/'conclusion.json');n=0
    for j,mode in enumerate(['native','tail32']):
        y=col(a[mode]);ref=y[:,1]-y[:,fac.idx('devNoPart')];cols=slice(11*j,11*j+11)
        for i,name in enumerate(FRAMES):
            sl=rowslice(i)
            for k,u in x.items():
                for metric,fn in [('record',lambda x:x),('part',part),('interaction',I)]:
                    near(rr(fn(ref[sl]),fn(u[sl,cols])),r[mode][name][k][metric][0]);n+=1
            for k,u in s.items():
                near(rr(I(ref[sl]),I(u[sl,cols])),v[mode][name]['fixed'][k]['simple'][0]);n+=1
            a1=y[sl,fac.idx('otherN')]-y[sl,2]
            a2=y[sl,fac.idx('aliasN')]-y[sl,2]
            true=((a1+a2)*(a1-a2)).sum(-1)
            for k,w in don.items():
                t,b0,c=[w0[sl] for w0 in np.split(w[:,cols],3)]
                diff=((b0-c)*(2*t-b0-c)).sum(-1)
                hit=np.where((abs(diff)<1e-12)|(abs(true)<1e-12),.5,(diff*true>0).astype(float))
                near(hit.mean(),v[mode][name]['win'][k][0]);n+=1
    return n
def checkhue():
    data=np.load(path.D/'scores.npz');r=read(hue.D/'conclusion.json');n=0
    # Independent orthogonal projector. Check the original 11D calculation against the retained ten.
    e=np.eye(11)[9]-1/11;e/=np.linalg.norm(e)
    J=np.eye(11)-np.outer(e,e)
    for mode,v in data.items():
        for i,name in enumerate(FRAMES):
            sl=rowslice(i);y=col(v[sl])
            for metric,fn in [('record',lambda x:x),('part',part),('interaction',I)]:
                def u(j):return fn(y[:,1]-y[:,j]).reshape(-1,11)
                target=u(17);block=target-u(11);unit=target-u(18)
                t=r[mode][name][metric]
                near(power(unit@e)/power(unit),t['energy']['white'][0])
                near(P(target@J,unit@J),t['ten']['unit'][0])
                near(P(target@J,block@J),t['ten']['middle'][0])
                near(P(target@J,(u(19)-u(18))@J),t['ten']['matched'][0])
                n+=1
    return n
def checklink(q):
    data=np.load(link.D/'scores.npz');r=read(link.D/'conclusion.json');n=0
    cat=audit.decisions(data['native'],q)
    for i,t in enumerate(lines(link.D)):
        need(q['cases'][i+DEV]['case_id']==t['case'] and list(cat[i])==[t[k] for k in link.ARMS],'decision')
    for mode,v in data.items():
        for i,name in enumerate(FRAMES):
            sl=rowslice(i);y=col(v[sl])
            for metric,fn in [('record',lambda x:x),('part',part),('interaction',I)]:
                z=fn(y[:,1]-y[:,2]);t=r[mode][name][metric]['full']
                for j,k in enumerate(link.ARMS):
                    near(P(z,fn(y[:,j]-y[:,2])),t['loss'][k][0])
                near(P(z,fn(y[:,6]-y[:,2]+y[:,5]-y[:,7])),t['tests']['med'][0])
                near(P(z,fn(y[:,5]-y[:,10])),t['tests']['recover'][0])
                near(P(z,fn(y[:,11]-y[:,10])),t['tests']['control'][0])
                near(P(z,fn(y[:,17]-y[:,16])),t['tests']['excess'][0])
                n+=1
    return int(cat.size),n
def badstage():
    mod=hue.failed;ix=read(mod.D/'index.json')
    need(file_sha(mod.D/'index.json')==hue.BAD and ix['state']=='failed' and 'decomposition' in ix['error'] and ix['files']==src.inventory(mod.D),'failed step')
    plan=read(mod.ROOT/'plan.json');pf=read(mod.PF)
    need(digest(plan)==pf['plan_sha256']==digest(mod.design()[0]),'failed plan')
    return dict(state='failed',index=hue.BAD,start=ix['start'],end=ix['end'],plan=pf['plan_sha256'],
            preflight=pf['preflight_id'],matches=len(pf['matches']),historical=len(pf['historical_matches']),
            bytes=sum(x.stat().st_size for x in mod.ROOT.rglob('*') if x.is_file()),receipt=file_sha(mod.PF))
@threadpool_limits.wrap(limits=2)
def main():
    disk(BASE);prior92()
    stages=dict(white=badstage())
    for mod in [pred,path,stress,hue,link]:
        key=mod.ROOT.name
        stages[key]=audit.stage(mod)
        _,q,s=mod.design()
        need(s==read(mod.D/'selection.json'),'settings')
        rep,tab,summary=mod.score(q,s,False)
        need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'replay '+key)
        src.write_csv(mod.D/'cases.csv',tab);src.write_csv(mod.D/'pairs.csv',summary)
    need(stages['predict']['index']==path.PAR==stress.PAR and stages['path']['index']==link.PAR==hue.PAR and
        stages['path']['end']<stages['link']['start'] and stages['white']['end']<stages['hue']['start'],'parents')
    counts=dict(fits=checkpred(),hue=checkhue())
    counts['path_choices'],counts['factorial']=checkpath(path,q)
    counts['link_choices'],counts['bridge']=checklink(q)
    out=dict(stages=stages,previous=REF92,script=file_sha(HERE/'p4492_verify.py'),counts=counts,
         bytes=sum(d['bytes'] for d in stages.values()),scope='same node only, no central registration',
         superseded='white: failed check on grouped colours. Use hue.')
    dest=BASE/'audit.json'
    if not dest.exists():save(dest,out)
    need(read(dest)==out,'manifest')
    print(parent.now(),counts,out['bytes'],file_sha(dest))
if __name__=='__main__':main()
