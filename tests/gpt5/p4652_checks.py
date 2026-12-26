"""Check token collisions and strength-matched sensitivity without reusing protection scores for selection."""
from p4652_atlas import *
def checks(tag):
    check_write(B,20<<20)
    p=B/(tag[0]+'1')
    a=read(B/(tag+'.json'))
    target=np.array([o['target']for o in a]);gold=np.array([o['gold']for o in a])
    hits,alias,tail,head=masks(a)
    lens=np.array([len(o['rows'][6]['ids'])==len(o['rows'][7]['ids']) for o in a])
    overlaps=read(p/'shared_rows.json')['repeated_across_segments']
    omit=~np.isin(I//2,np.array(overlaps)//2)
    s=np.load(p/'eval.npz')['scores'].astype(float)
    pred=s[0].argmax(-1)
    correct=(pred[:,6:8]==gold[:,None]).all(1)
    shift=np.stack([f(y,target)-f(s[0],target)for y in s])
    out={}
    for key,mask in dict(tail=tail,length=tail&lens,noMixed=tail&omit,correct=tail&correct,both=tail&lens&correct,all=tail&lens&correct&omit).items():
        out[key]=dict(n=int(mask.sum()),families=int(mask.reshape(-1,2).any(1).sum()))
        for j,k in zip([1,4,5,6,7],['G','T','TE','TW','A']):
            out[key][k]=ci(shift[j,:,6]-shift[j,:,7],mask)
        out[key]['interaction']=ci((shift[4]-shift[5]-shift[6])[:,6]-(shift[4]-shift[5]-shift[6])[:,7],mask)
    # Verify structural zeros for E updates with no shared row of this arm in control prompt.
    from tokenizers import Tokenizer
    t=Tokenizer.from_file(str((Q if tag=='qwen'else G)/'tokenizer.json'))
    for k,suffix in [(2,False),(5,True)]:
        M=[]
        for o in a:
            genus=set(t.encode(o['name'].split()[0],add_special_tokens=False).ids)
            ids=set(t.encode(o['name'],add_special_tokens=False).ids)
            active=ids-genus if suffix else genus
            M.append([not active.intersection(r['ids'])for r in o['rows']])
        M=np.asarray(M)
        out['suppressed'+str(k)]=dict(n=int(M.sum()),max=float(abs(s[k]-s[0])[M].max()))
        assert out['suppressed'+str(k)]['max']<.002
    # Scores at a common lead below success, training readout diagnostic only.
    q=np.load(p/'cal.npz');l=q['lead'][:2]
    ls=np.minimum(l[0].max(0),l[1].max(0))
    b=q['base'];mask=np.arange(11)==target[:,None]
    l0=(b*mask).sum(-1)-np.where(mask,-np.inf,b).max(-1)
    goal=np.minimum(-.25,(l0+ls)/2)
    take=np.where((l<0)&(l>l0),abs(l-goal),np.inf).argmin(1)
    best=l[np.arange(2)[:,None],take,I]
    ok=(l0<0)&(ls<0)&(best>l0).all(0)&(best<0).all(0)&(abs(best[0]-best[1])<=.5)
    out['subthresholdTrainingOnly']=dict(n=int(ok.sum()),gain=[ci(h-l0,ok)for h in best],index=I[ok].tolist(),dose=q['doses'][take][:,ok].tolist())
    write(B/(tag+'_checks.json'),out)
    print(tag,out['length'],out['both'],out['subthresholdTrainingOnly']['n'])
if __name__=='__main__':checks(sys.argv[1])
