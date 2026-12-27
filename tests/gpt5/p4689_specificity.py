"""Exploratory nested control, same colour, same common-name length in both models."""
from p4689_review import *
def evaluate():
    rows=read(B/'qwen_test.json')
    pairs=read(B/'pairs.json')
    genus=lambda j:rows[j]['names'][0].split()[0]
    out={}
    for name,sel in [('same_family',lambda r:r['family']==r['foilFamily']),
                     ('same_genus',lambda r:genus(r['i'])==genus(r['k'])),
                     ('excl_rosaceae',lambda r:'Rosaceae'not in (r['family'],r['foilFamily']))]:
        for strict in [0,1]:
            group=[r for r in pairs if sel(r)and (not strict or r['clean'])]
            obj=sorted(set(r['obj']for r in group))
            if not obj:continue
            fam=[next(r['family']for r in group if r['obj']==j)for j in obj]
            record=dict(n=len(obj),families=len(set(fam)),pairs=len(group))
            for tag in models:
                average=[np.mean([np.mean([r[tag][2]for r in group if r['obj']==j and r['f']==f])
                         for f in sorted(set(r['f']for r in group if r['obj']==j))])for j in obj]
                record[tag]=ci(average,fam)
            out[name+('_clean'if strict else '')]=record
    # Within the SAME recipient and template, contrast nearest and distant controls.
    for strict in [0,1]:
        keep=[r for r in pairs if not strict or r['clean']]
        groups={}
        for r in keep:
            bucket=groups.setdefault((r['obj'],r['family'],r['f']),[[],[]])
            bucket[int(genus(r['i'])!=genus(r['k']))].append([r[t][2]for t in models])
        paired={k:np.mean(v[1],0)-np.mean(v[0],0)for k,v in groups.items()if all(v)}
        keys=sorted(set(k[:2]for k in paired))
        if not keys:continue
        mat=np.array([np.mean([x for k,x in paired.items()if k[:2]==key],0)for key in keys])
        fam=[k[1]for k in keys]
        out['other_minus_same'+('_clean'if strict else '')]=dict(n=len(keys),families=len(set(fam)),
               frames=len(paired),**{t:ci(mat[:,j],fam)for j,t in enumerate(models)})
    write(B/'specificity.json',out)
    for k,row in out.items():print(k,row['n'],row['families'],*[np.array(row[t]).round(3).tolist()for t in models])
if __name__=='__main__':evaluate()
