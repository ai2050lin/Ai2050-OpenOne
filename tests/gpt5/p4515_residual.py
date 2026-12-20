"""P4515 remove congeneric average score. Cross-validated prediction and precision accounting."""
from p4515_shuffle import *
from p4515_transfer import T15
RES=R15/'residual'
RSPEC=dict(helpers={k:file_sha(HERE/k) for k in ['p4515_facts.py','p4515_comparators.py','p4515_screen.py','p4515_shuffle.py']},
 question='Does a within-genus score deviation persist across a different name, without assuming an object address? P4514 right endpoint and P4515 transfer used earlier 85 genera. Apply fixed hs33..39 to the entire new screen, separate old matches and outcome-independent unasked subset. Diagnostic readout only.',
 primary='Family-fold calibration of one nonnegative slope, learned from all other collision-free multi-member genera independent of reference. For each species and input subtract the genus mean score separately for each of four slots. A known roster of both names is supplied. Predict the actual centered final 11-vector deviation by mean hs33..39 deviation of same-name opposite frame, same-frame opposite name, or opposite name and frame. Compute 1-SSE/energy (output harm negative), and paired slope-free C. Pool squared error equally by genus before ratio. Report raw energy fraction not explained by genus means and number of effective genera. Equal-family bootstrap 4000 seed4475. Compare same references, early hs20..27 and opposite-name final as control.',
 alternative='With only the score deviation among 11 colors, do reference assignment or top group recovery improve? Fixed same-genus centering, no answers used. Test each name separately and other-name average, full score, subtract half or all mean; additionally measure charge of gold in centered score relative to random assignment to a congener (mean zero analytically). Dominant bias may be useful. These are supervised-by-roster diagnostics only. Primary scopes collision-free different and strict different. Require both >=20 genera, both-switch R>.10 with lower>0, gain over early>.05 with lower>0 and centered top gain>.05 with lower>0 in each before proceeding. Other selections exploratory. No new model intervention.')
def paired15(v):
    return v[:,::-1,::-1]
def residual15(q,log):
    items,qs,raw,full,y=panels15(q);lens,_=native_weights(q)
    layers=[*range(20,28),*range(33,41)]
    for root in [RD,DG]:files15(root,[f'hs{l}.npy' for l in layers])
    z=[]
    for j,l in enumerate(layers):
        v=load15(qs,l)[:,3]
        a=lens(f64(v).astype('f')).reshape(len(items),2,2,11)
        z.append(a.astype(float))
        if j%3==0:log('hs'+str(l),j+1,18)
    z=np.stack(z);orig=raw[...,:11].astype(float)
    err=float(abs(z[-1]-orig).max());agreement=float((peak15(z[-1])==peak15(orig)).mean())
    need(err<=.15 and agreement>=.995,'anchor '+str((err,agreement)))
    final=orig
    x=dict(late=z[8:-1].mean(0),early=z[:8].mean(0),final=final)
    variants={'form':lambda w:w[:,::-1],'name':lambda w:w[:,:,::-1],'both':paired15}
    def basis(i):
        return {k:centered15(v[i]-v[i].mean(0,keepdims=True)) for k,v in x.items()}
    def meanright(z,i):
        return float((peak15(z)==y[i,None,None]).mean())
    groups=sets15(items);train=genus15(items,y,groups['clean'])+genus15(items,y,groups['clean'],False)
    calibration=defaultdict(dict)
    for (f,g),i in train:
        p=basis(i);t=p['final']
        for name,v in p.items():
            for tag,fn in variants.items():
                a=fn(v);calibration[name+'_'+tag][(f,g)]=[(a*t).mean(),(a*a).mean()]
    def coef(key,f):
        vals=calibration[key];num,den=np.sum([v for k,v in vals.items() if k[0]!=f],axis=0)
        return max(0,float(num/max(den,1.e-15)))
    rows=[];table=[];out={}
    for label,mask,diff in [('clean',groups['clean'],True),('strict',groups['strict'],True),('unused',groups['unused'],True),
            ('same',groups['clean'],False),('strictSame',groups['strict'],False)]:
        cases=genus15(items,y,mask,diff)
        lines=[];fam=[]
        for (f,g),i in cases:
            fam.append(f);p=basis(i);t=p['final'];h=final[i]
            row=dict(case=label+'_'+f+'_'+g,family=f,genus=g,n=len(i),den=(t*t).mean(),total=(centered15(h)**2).mean(),
                original=meanright(h,i),half=meanright(h-.5*h.mean(0),i),demean=meanright(t,i),
                bothNames=meanright(t.mean(2,keepdims=True),i),reference=float(t[np.arange(len(i)),:,:,y[i]].mean()))
            for name,v in p.items():
                for tag,fn in variants.items():
                    a=fn(v);key=name+'_'+tag;slope=coef(key,f)
                    row[key]=((t-a*slope)**2).mean()
                    row[key+'_C']=(a*t).mean()*2
                    row[key+'_energy']=(a*a).mean()
            rows.append(row);lines.append(row)
        def arr(k):return np.array([r[k] for r in lines],float)
        fam=np.array(fam);den=arr('den');g=len(lines)
        summary=dict(genera=g,n=int(arr('n').sum()),families=len(set(fam)),
             effective=float(den.sum()**2/(den**2).sum()),energyFraction=ratio(den,arr('total'),fam),
             charge=ci15(arr('reference'),fam))
        for m in ['original','half','demean','bothNames']:
            summary[m]=dict(acc=ci15(arr(m),fam),gain=ci15(arr(m)-arr('original'),fam))
        for key in calibration:
            err0=arr(key)
            s=summary[key]=dict(R=ratio(den-err0,den,fam),C=ratio(arr(key+'_C'),den+arr(key+'_energy'),fam),
                vsEarly=ratio(arr('early_'+key.split('_')[1])-err0,den,fam))
            table.append(dict(scope=label,method=key,n=g,R=s['R'][0],low=s['R'][1],high=s['R'][2],
                 gainEarly=s['vsEarly'][0],lowEarly=s['vsEarly'][1],concord=s['C'][0]))
        v=summary['late_both'];summary['passed']=bool(g>=20 and v['R'][0]>.1 and v['R'][1]>0
              and all(a[0]>.05 and a[1]>0 for a in [v['vsEarly'],summary['demean']['gain']]))
        out[label]=summary
    log('summary',18,18)
    return dict(anchor=[err,agreement],scopes=out,passed=all(out[k]['passed']for k in ['clean','strict'])),rows,table
if __name__=='__main__':stage15(RES,residual15,RSPEC,[A15,G15,F15,PERM,T15])
