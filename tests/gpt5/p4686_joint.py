"""Dual eligibility, ambiguity strata and object-level stability diagnostics."""
from p4686_metrics import *
def shared():
    doc=read(B/'qwen_test.json')
    other=read(B/'glm_test.json')
    for a,b in zip(doc,other,strict=True):
        assert {k:v for k,v in a.items()if k!='ids'}=={k:v for k,v in b.items()if k!='ids'}
    source=np.array([r['source']for r in doc])
    target=np.array([r['goal']for r in doc])
    frame=np.array([r['frame']for r in doc])
    obj=np.array([r['group']for r in doc])
    idx=np.arange(len(doc))
    diff=source!=target
    data={tag:dict(np.load(B/tag[0]/'arms.npz')) for tag in models}
    win={tag:grid['base'].argmax(1) for tag,grid in data.items()}
    both={tag:(z==source)&(z[idx^1]==target)for tag,z in win.items()}
    good=both['qwen']&both['glm']&diff
    whole=np.unique(obj[good])
    out=dict(sharedObjects=whole.tolist(),byFrame=[int((good&(frame==j)).sum()//2)for j in range(4)],
        names=[doc[j*8]['object'] for j in whole],fullyStable=int(good.reshape(-1,8).all(1).sum()))
    records={key:[r[key]for r in doc] for key in ['object','frame','role','text','source','goal']}
    records.update(dual=good)
    for tag in models:
        matrix=data[tag]
        records[tag]=win[tag]
        d={}
        for cohort,mask in dict(dual=good,qualified=both[tag]&diff,allDiff=diff,
            # Exploratory exclusion of shells, nuts, pods and overt colour morphemes.
            restricted=diff&~np.isin(obj,[10,11,*range(33,42),44])).items():
            results=dict(n=int(mask.sum()),objects=int(len(np.unique(obj[mask]))),
                baseCorrect=int((mask&(win[tag]==source)).sum()),both=int((mask&both[tag]).sum()//2))
            for k in levels:
                def classid(arm):return matrix[f'{k}_{arm}'].argmax(1)
                metrics={}
                for arm in ['E','C','individual','full','half','raw','random0','random1','random2','other0','other1']:
                    z=classid(arm)
                    metrics[arm]=[int((mask&(z==target)).sum()),int((mask&(z!=classid('half'))).sum())]
                    if cohort=='dual':records[f'{tag}_{k}_{arm}']=z
                results[k]=metrics
            d[cohort]=results
        out[tag]=d
    table(B/'aligned.csv',records)
    write(B/'joint.json',out)
    print(out['names'],out['byFrame'],out['fullyStable'])
    for tag in models:print(tag,out[tag]['dual'])
if __name__=='__main__':shared()
