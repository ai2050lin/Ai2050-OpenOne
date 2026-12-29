"""Secondary diagnostic after seeing Qwen; fixed shared choice before GLM/Llama suffix.
Assuming locally linear output, choose amount in {0,0.5,1} from sealed predicted p,e.
Only actual measured endpoints score the decision. Unit of decision = group of 16.
"""
from p4743_score import *
def policy(tag):
    doc,L,e,out=dataset(tag)
    masks0,_,_=masks(tag,doc,L,out)
    nat=L['free_own'];w=win(nat);base=L['free_omit']
    names=['free_omit','free_half','free_alias'];doses=np.array([0.,.5,1.])
    groupCosts=np.stack([avg(mse(L[k]-nat))for k in names],1)
    wins=np.stack([win(L[k])for k in names],1)
    actions={'none':np.zeros(368,int),'half':np.ones(368,int),'full':np.full(368,2,int)}
    for k in ['lex','hs0','hs8','hs14']:
        pred=avg(e[k])
        actions[k]=(2*pred[:,1,None]*doses-pred[:,2,None]*doses**2).argmax(1)
    actions['oracle']=groupCosts.argmin(1)
    result={};denom=groupCosts[:,0]
    for name in ['all','daily','plant','dailySame','plantGenus','ownGroup','ownDaily','ownPlant']:
        sel=masks0[name];f=sel[::16]
        if not f.any():continue
        result[name]={}
        for key,c in actions.items():
            o=wins[np.arange(len(w)),c.repeat(16)]
            cost=groupCosts[np.arange(len(c)),c]
            result[name][key]=dict(count=np.bincount(c[f],minlength=3).tolist(),skill=1-cost[f].sum()/denom[f].sum(),
                  match=int((c[f]==actions['oracle'][f]).sum()),positive=int((cost[f]<denom[f]).sum()),
                  negative=int((cost[f]>denom[f]).sum()),fix=int((sel&(win(base)!=w)&(o==w)).sum()),harm=int((sel&(win(base)==w)&(o!=w)).sum()))
    write(R/f'{tag}_policy.json',result)
    print(tag,[(k,round(v['skill'],4),v['count'],v['fix'],v['harm'])for k,v in result['all'].items()])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:policy(tag)
