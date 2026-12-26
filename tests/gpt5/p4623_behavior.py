from p4623_score import *
def totals(ed,b,v):
    # ed [pairs, directions, 20 positions,13]; base [pairs,20 positions,13]
    def choices(z):
        ans=z[...,:11].argmax(-1);ans[...,12:16]=z[...,12:16,11:].argmax(-1)+11
        return ans
    y=choices(ed);old=choices(b);harm=y!=old[:,None]
    gold=np.array([r['gold']for r in v]);target=np.array([r['target']for r in v])
    eligible=(old[:,:8]==gold[:,None]).all(1)
    learner=np.empty((len(v),2,2,4),bool)
    off=ed-b[:,None]
    for c in [slice(0,12),slice(16,20)]:
        z=off[:,:,c,:11];z-=z.mean(-1,keepdims=True)
    o=off[:,:,12:16,11:];o-=o.mean(-1,keepdims=True)
    peak=abs(off[:,:,:,:11]).max(-1);peak[:,:,12:16]=abs(o).max(-1)
    for r in range(2):
        for j in range(2):
            ix=(np.arange(4)^r)+4*j
            learner[:,r,j]=y[:,r,ix]==target[:,None]
            harm[:,r,ix[[0,2]]]=False;peak[:,r,ix[[0,2]]]=0
    perfect=learner[:,:,:,[0,2]].all(-1)
    goal=perfect.all(2)
    local=goal&~harm[:,:,:16].any(-1)
    good=local&~harm[:,:,16:].any(-1)
    shift=peak.max(-1)
    stats=dict(eligible=count(eligible),goals=count(goal),each=perfect.sum((0,1)).tolist(),byRole=learner.sum((0,1)).tolist(),
        local=count(local),localBoth=count(local.all(1)),full=count(good),both=count(good.all(1)),ids=np.where(good.all(1))[0].tolist(),
        eligibleFull=count(good[eligible]),eligibleBoth=count(good[eligible].all(1)),strict=count((good&(shift<=.25)).all(1)),drift=float(shift.mean()),
        harm=count(harm),byAttribute=harm.reshape(len(v),2,5,4).sum((0,1,3)).tolist())
    return stats,dict(goal=goal,local=local,full=good,harm=harm,roles=learner,drift=shift,eligible=eligible,old=old,choice=y)
def main():
    check_write(V,1<<23)
    v=panel();n=len(v)
    c=np.load(checked23('core1')/'out.npz');g0=np.load(checked23('guard1')/'out.npz')
    b=np.concatenate([c['base'][:,:,12:20],g0['base']],2).astype(float)
    ed=np.concatenate([c['edits'][...,:8,:],g0['edits']],4).astype(float)
    report={};out={};stats={}
    for i,m in enumerate(methods):
        for j,k in enumerate(states):
            name=m+'_'+k;u=ed[:,i,j]
            tab,y=totals(u,b[:,0],v)
            tab['vsAssoc']=totals(u,b[:,[0,1,2,1][j]],v)[0]
            stats[name]=y;report[name]=tab
            out.update({name+'_'+a:t0 for a,t0 in y.items()})
            print(name,tab['each'],tab['goals'],tab['harm'],tab['byAttribute'],tab['full'],tab['both'])
    unif=b[:,0].copy()
    # A constant across both roles, both directions, and all colour questions
    unif[:,:12,1]+=6;unif[:,16:,1]+=6
    assert all(u['target']==1 for u in v)
    report['uniform']=totals(np.stack([unif,unif],1),b[:,0],v)[0]
    report['contrasts']={}
    for a,f in [('guard_'+k,'plain_'+k)for k in states]+[(m+'_refresh',m+'_true')for m in methods]+[(m+'_true',m+'_swap')for m in methods]:
        x=stats[a];z=stats[f];delta=x['harm']*1.-z['harm']
        c1=x['roles'].astype(float)-z['roles']
        report['contrasts'][a+'-'+f]=dict(goals=ci23(x['goal']*1.-z['goal']),harm=ci23(delta),alias=ci23(c1[:,:,:,2]-c1[:,:,:,3]),wins=ci23(x['full']*1.-z['full']),
            saved=count(z['harm']&~x['harm']),added=count(x['harm']&~z['harm']))
    write(V/'behavior.json',report);np.savez(V/'behavior.npz',**out)
if __name__=='__main__':main()
