"""Cross-panel summaries, all centered within the candidate vocabulary. No GPU."""
from p4722_score import *
def more(tag):
    folder=R/tag
    v=np.load(folder/'test.npz')
    bh=np.load(folder/'behavior.npz')
    k=round(describe(tag)['blocks']*.85)
    p=np.load(folder/f'prediction{k}.npz')
    pr=read(folder/'predict.json');rng=np.random.default_rng(4722)
    err=p['error'][:,:,:,1]
    zero=p['zero'][:,:,1]
    W=rng.multinomial(len(test),np.ones(len(test))/len(test),size=5000)
    inds=[pr['columns'].index(i)for i in ['length','form','name0','joint8','joint14']]
    r=1-(err[:,inds]@W.T)/(zero@W.T)[:,None,:]
    estimates=r.mean(0)
    bounds=np.quantile(estimates,[.025,.975],axis=1)
    pred14=pr['scores'+str(k)]['mean'][inds[-1]][1]
    arm=read(folder/'summary.json')[str(k)]
    sq=np.load(folder/f'square{k}.npy')
    group=np.load(folder/f'groups{k}.npz')
    shared=[len(set(group['ids'][a])&set(group['ids'][b])) for a,b in itertools.permutations(range(4),2)]
    win=np.array(arm['recovery'][1])[off]
    pos=np.array([1,4,8,14,len(v['hs'])-1])
    ls=v['hs'][pos][:,test][:,:,off].mean((1,2))
    bv=v['branch'][pos-1][:,:,test][:,:,:,off].mean((2,3))
    # Use only the held long prompt for descriptive behavior; both prompts for stability
    natural=v['scores'+str(k)][0]
    profile=[]
    for b,(lo,hi) in enumerate(ranges):
        valid=(bh['flags'][:,b]==2)&validset
        match=np.stack([np.argmax(natural[:,:,b,lo:hi],axis=-1) for _ in [0]])[0]
        d=np.array([margins(natural[i,:,b],pairs[i],b)for i in np.where(valid)[0]])
        pt=dict(n=len(d),different_top=count(match[valid,0]!=match[valid,1]),positive=count(d>0),mean=float(d.mean())if len(d)else None)
        profile.append(pt)
    groupmaps=[]
    for b in range(4):
        x=group['ids'][b]
        groupmaps.append(dict(top=x[:12].tolist(),rank9998=int(np.where(x==9998)[0][0]+1)if 9998 in x else None))
    strict=[]
    for b in (0,2,3):
        keep=(bh['flags'][:,b]==2)&validset
        if b==0:keep&=np.array([p['kind']!='A'for p in pairs])
        strict.append([count(keep),count(bh['correct'][keep,0,:,1,b].all(-1)),count(bh['correct'][keep,0,:,:,b].all((1,2)))])
    answer=dict(early=ls.tolist(),branches=bv.tolist(),depths=pos.tolist(),top=groupmaps,strict=strict,
                predict=dict(estimate=pred14,interval=bounds[:,-1].tolist(),
                over_form=np.quantile(estimates[-1]-estimates[1],[.025,.975]).tolist()),
                overlap_corr=float(np.corrcoef(shared,win)[0,1]),behavior=profile)
    print(tag,ls.round(3),np.round(bounds[:,-1],3),strict,profile[3])
    write(folder/'analysis.json',answer)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:more(tag)
