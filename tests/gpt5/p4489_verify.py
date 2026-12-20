"""P4489 same-node audit. Rebuild all 6 reports and check answers and contrasts from raw scores."""
from p4489_small import *
import p4473_verify as audit,p4489_rank as rank,p4489_effect as effect
import p4489_upstream as up,p4489_identity as ident,p4489_symmetric as capture,p4489_balanced as sy

def interaction(x):
    return np.concatenate([x[::8]+x[6::8]-x[2::8]-x[4::8],
                           x[1::8]+x[7::8]-x[3::8]-x[5::8]],axis=-1)

def close(x,y):
    need(np.isclose(x,y,rtol=1e-8,atol=1e-9),'metric mismatch')

def check_metrics(mod,q,rep,quality):
    data=np.load((capture.D if mod==sy else mod.D)/'scores.npy')
    picks=audit.decisions(data,q)
    need(picks.shape==(2*HOLD,mod.L),'vote shape')
    for j,row in enumerate(lines(mod.D)):
        need(row['case']==q['cases'][DEV+j]['case_id'] and list(picks[j])==[row[k] for k in mod.ARMS],'order or vote')
    x=data[...,:11].astype(float)
    x-=x.mean(-1,keepdims=True)
    for i,frame in enumerate(['card','profile']):
        sl=slice(i*HOLD,(i+1)*HOLD);y=x[sl];v=picks[sl];r=rep[frame]
        ref=y[:,0]-y[:,2]
        if mod==effect:
            for j,k in enumerate(mod.ARMS):
                p=y[:,0]-y[:,j]
                for a,c,name in [(ref,p,'R'),(interaction(ref),interaction(p),'I')]:
                    close(1-((a-c)**2).sum()/(a*a).sum(),r[k][name][0])
                ch=(v[:,0]!=v[:,j])
                detail=quality[frame]['quality'][k]
                need(detail['flips']==ch.sum() and detail['colors']==(ch&(v[:,0]>=0)&(v[:,j]>=0)).sum(),'colors')
            continue
        nets=[]
        for win in ['5','20']:
            def vote(key):return y[:,mod.idx(key)]
            if mod==up:net=vote('wrong'+win)-vote('live'+win)
            else:
                def diff(key):return (vote(key+win+'+')-vote(key+win+'-'))/2
                net=diff('live')-diff('wrong')
            nets.append(net)
        measures=[(r['5']['net'],nets[0]),(r['20']['net'],nets[1])]
        if mod==sy:measures.append((r['diff'],nets[0]-nets[1]))
        for obj,p in measures:
            for a,c,key in [(ref,p,'record'),(interaction(ref),interaction(p),'interaction')]:
                close((a*c).sum()/(a*a).sum(),obj[key][0])
    return picks.size

@threadpool_limits.wrap(limits=4)
def main():
    disk(BASE);sy.prior();ident.prior()
    stages={};reports={};count=0
    for mod in (span,rank,effect,up,ident,sy):
        key=mod.ROOT.name;stages[key]=audit.stage(mod)
        plan,q,s=mod.design()
        need(read(mod.D/'selection.json')==s,'settings '+key)
        rep,tab,sums=mod.score(q,s,False)
        need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'rebuild '+key)
        src.write_csv(mod.D/'cases.csv',tab)
        if sums:src.write_csv(mod.D/'pairs.csv',sums)
        reports[key]=rep
    ix=read(capture.D/'index.json');pf=read(capture.PF)
    need(not any(set(x['reasons'])&{'same_analysis_key','same_acquisition_key'} for x in pf['matches']),'dup')
    stages['symmetric']=dict(state=ix['state'],replacement='balanced',index=sy.PAR,
        bytes=sum(x.stat().st_size for x in capture.ROOT.rglob('*') if x.is_file()),
        receipt=file_sha(capture.PF),preflight=pf['preflight_id'],plan=pf['plan_sha256'],
        matches=len(pf['matches']),historical=len(pf['historical_matches']),start=ix['start'],end=ix['end'])
    ordered=['span','effect','upstream','symmetric']
    need(all(stages[a]['end']<stages[b0]['start'] for a,b0 in zip(ordered,ordered[1:])),'gpu serial')
    locked=np.load(rank.D/'locked.npy',mmap_mode='r')
    for i,l in enumerate(HEAD):
        need(np.allclose(actual(l,q)[DEV:],locked[rank.GROUPS.index('full'),i],atol=1e-6,rtol=1e-6),'locked V')
    for mod in [effect,up,sy]:
        count+=check_metrics(mod,q,reports[mod.ROOT.name],reports['identity'])
    out=dict(stages=stages,reference=REF,bytes=sum(s['bytes'] for s in stages.values()),decisions=int(count),
             script=file_sha(HERE/'p4489_verify.py'),scope='same-node local, no central registration')
    dest=BASE/'audit.json'
    if not dest.exists():save(dest,out)
    need(read(dest)==out,'audit drift')
    print(parent.now(),count,'verified',file_sha(dest))

if __name__=='__main__':main()
