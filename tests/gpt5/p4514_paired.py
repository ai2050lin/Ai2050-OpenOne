"""Post-hoc P4478 single-species, same-anchor comparison under right padding."""
from p4514_corrected import *
PAIR14=BASE14/'paired'
PAIRSPEC=dict(idea='A fairer comparison holds fixed one anchor, the exact pair of colors, family, physical input convention, frame, order, registers, window and species count. Scores for the 69 across-genus and 85 within-genus designs are not directly comparable.',
  protocol='P4478 NP flower. For each oriented A and true within-genus B of different color, replace only B by every other genus in its family having exactly B color. Prespecify separately B2 from original diff panel (primary), B2 from same panel (sensitivity for selection), then union. Average alternatives per A, available A per genus, genera per family, then families equally. Same score-logit assignment with half ties in each of 8 layers x 2 registers. Report bootstrapped 95% family intervals. Also report full token top ties separately.',
  rule='Exploratory only. Require both pools >=10 families, gain of other genus over sibling >=.10 with lower>0 and same sign both registers before prioritizing genus as explanation. Regardless of outcome do not infer genus storage, no blind claims.')
def pair14(q,log):
    ids=dict(corrected=index14(COR),right=file_sha(RD/'index.json'))
    need(ids['right']==read(COR/'local'/'conclusion.json')['replay'] and src.inventory(RD)==read(RD/'index.json')['files'],'right')
    questions=read(RD/'questions.json');items=questions[680:1360:4]+questions[2040:2720:4]
    lens,_=native_weights(q);z=[]
    for l in range(33,41):
        a=np.load(RD/f'hs{l}.npy',mmap_mode='r')
        x=np.concatenate([a[680:1360:2,1],a[2040:2720:2,1]])
        z.append(lens(f64(x).astype('f')).astype(float).reshape(340,2,11))
    z=np.stack(z);log('part',1,2)
    y=np.array([r['gold'] for r in items])
    def value(i,j):
        v=z[:,i,:,y[i]]+z[:,j,:,y[j]]-z[:,i,:,y[j]]-z[:,j,:,y[i]]
        return .5+.5*signs(v)
    rows=[];out={};results=[]
    for key,pool in [('diff',range(170)),('same',range(170,340)),('union',range(340))]:
        h={};count=0
        for i in range(170):
            a=items[i];b0=items[i^1]
            candidates=[j for j in pool if items[j]['family']==a['family'] and items[j]['genus']!=a['genus'] and y[j]==y[i^1]]
            if not candidates:continue
            primary=value(i,i^1).mean(0)
            alternate=np.mean([value(i,j) for j in candidates],axis=(0,1))
            h.setdefault(a['family'],{}).setdefault(a['genus'],[]).append(np.stack([primary,alternate]))
            count+=len(candidates)
            rows.append(dict(case=key+'_'+str(i),family=a['family'],anchor=a['taxon'],sibling=b0['taxon'],
                    others='|'.join(items[j]['taxon'] for j in candidates),withinTax=primary[0],withinCommon=primary[1],
                    crossTax=alternate[0],crossCommon=alternate[1]))
        v=np.array([np.mean([np.mean(x,0) for x in groups.values()],0)for groups in h.values()])
        dr=draw14(np.array(list(h)));dr/=len(h)
        delta=(v[:,1]-v[:,0]);gain=dr@delta.mean(1);lo,hi=np.quantile(gain[1:],[.025,.975]).tolist()
        good=bool(len(h)>=10 and gain[0]>=.1 and lo>0 and delta.mean(0).min()>0)
        out[key]=dict(families=len(h),genera=sum(map(len,h.values())),anchors=sum(len(x) for g in h.values() for x in g.values()),
            alternatives=count,within=float(v[:,0].mean()),cross=float(v[:,1].mean()),gain=[float(gain[0]),lo,hi],
            byName=v.mean(0).tolist(),passed=good)
        results.append(dict(pool=key,within=v[:,0].mean(),cross=v[:,1].mean(),gain=gain[0],low=lo,high=hi,passed=good))
    raw=np.load(RD/'scores.npy');ans=grid.b.color(raw,q)
    target=ans[:1360].reshape(2,85,2,2,2)==y[:170].reshape(1,85,2,1,1)
    _,orig=materials14(q);oldAns=grid.b.color(orig,q);both=(raw[:,13]>raw[:,14])&(orig[:,13]>orig[:,14])
    fact=dict(ties=int((raw[:,13]==raw[:,14]).sum()),oldTies=int((orig[:,13]==orig[:,14]).sum()),
        bothUnique=int(both.sum()),diffUnique=int((both&(raw[:,11]!=orig[:,11])).sum()),slot=int((raw[:,11]!=orig[:,11]).sum()),
        classChanged=int((ans!=oldAns).sum()),correctAll=int(target.sum()),correctNP=int(target[...,0].sum()),
        stableSpecies=int(target[...,0].all((0,3)).sum()),joint=int(target[...,0].all((0,2,3)).sum()),
        bothEach=target[...,0].all(2).sum(1).tolist(),bothWords=target[...,0].all((0,3)).astype(int).sum(1).tolist())
    log('done',2,2)
    return dict(index=ids,results=out,hard=fact,passed=out['diff']['passed'] and out['same']['passed']),rows,results
if __name__=='__main__':stage14(PAIR14,pair14,PAIRSPEC)
