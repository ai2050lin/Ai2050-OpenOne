"""What survives all ten name and frame variants? Preserve every failure and match explicitly."""
from p4521_capture import *
from p4521_views import parts21
C21=ROOT21/'coverage'
def stack21(q):
    x=readcsv16(O21);ids=[int(v['i'])for v in x if v['selected']=='True'and v['status']=='additional']
    items,qs,raw,full,y=panels15(q)
    rows=read(D21/'questions.json')
    ss=po.combine15(rows,np.load(D21/'scores.npy'),np.load(RD/'scores.npy'))
    need(ids==[v['i']for v in rows[::6]],'additional')
    z=np.concatenate([raw[ids],ss.reshape(-1,3,2,16)],1).transpose(0,2,1,3)
    return items,qs,rows,x,ids,z
def coverage21(q,log):
    items,qs,rows,ref,ids,z=stack21(q)
    m,prior,f,p,h,tr,te=data21()
    labels=np.array([v['gold']for v in items])
    allidx=[int(v['i'])for v in ref if v['selected']=='True']
    values=[];new=[];names=[]
    for i in allidx:
        v=ref[i];s=int(v['prior'])
        if s>=0:
            need(v['code']==m['a'][s]['code'],'legacy');values.append(prior[f[s]])
        else:values.append(z[ids.index(i)])
        new.append(s<0);names.append(items[i])
    z=np.stack(values)
    w=winner15(z,q);y=labels[allidx];new=np.array(new)
    good=w==y[:,None,None];stable=good.all((1,2))
    need(good[:,:,:2].all(),'conditional')
    hit=(w>=0).mean((1,2))
    cases=[];pairs=[];summary=[]
    for j,i in enumerate(allidx):
        v=items[i]
        def colors(r):return '|'.join(inv.HUES[t] if t>=0 else '?'for t in r)
        cases.append(dict(code=v['code'],family=v['family'],genus=v['genus'],taxon=v['taxon'],common=v['common'],gold=inv.HUES[y[j]],
            additional=bool(new[j]),outside56=ref[i]['outside56'],screen=i,scope=hit[j],tenOK=bool(stable[j]),correct=int(good[j].sum()),
            science=colors(w[j,0]),vernacular=colors(w[j,1])))
    for j,k in itertools.combinations(range(len(names)),2):
        a,b0=names[j],names[k]
        if (a['genus'],a['family'],y[j])!=(b0['genus'],b0['family'],y[k]):continue
        pairs.append(dict(family=a['family'],genus=a['genus'],gold=inv.HUES[y[j]],A=a['taxon'],B=b0['taxon'],i=j,j=k,
            additional=bool(new[j]and new[k]),both=bool(stable[j]and stable[k]),outside56=ref[allidx[j]]['outside56']=='True'))
    need(len(pairs)==106 and sum(x['additional'] for x in pairs)==64,'pairs')
    log('all',1,2)
    for label,mask in [('all',np.ones(len(new),bool)),('additional',new),('old',~new),('outside56',np.array([r['outside56']=='True'for r in cases]))]:
        for name,color in [('any',np.ones(len(y),bool))]+[(inv.HUES[c],y==c)for c in sorted(set(y))]:
            sel=mask&color
            if not sel.any():continue
            p0=[r for r in pairs if sel[r['i']]and sel[r['j']]]
            keep=[r for r in p0 if r['both']]
            summary.append(dict(scope=label,color=name,n=int(sel.sum()),correct6=int(good[sel,:,2:].sum()),asked=int(sel.sum())*6,ten=int(stable[sel].sum()),
                pairN=len(p0),pairOK=len(keep),speciesInPairs=len({r[k]for k in ('A','B')for r in keep}),
                genera=len({(v['family'],v['genus'])for v in keep}),families=len({v['family']for v in keep})))
    root=C21/'local';csv16(root,'neighbors.csv',pairs,sys.argv[1]=='local')
    archive20(C21,screen=allidx,z=z,additional=new,labels=y,w=w)
    ln=next(r for r in summary if r['scope']=='additional' and r['color']=='any')
    return dict(main=ln,ready=ln['genera']>=20 and ln['families']>=10,limit='Prior four successes required by selection. Extra six forms are not independent facts. No direct organ or edit evidence.'),cases,summary
if __name__=='__main__':
    stage21(C21,coverage21,'Combine only by screen index. All 89 preselected species, previously queried 25 separate from 64 additional. Count simultaneous unique whole-vocabulary target answers across all ten. Publish every eligible pair and denominator, no threshold tuning. Cohort support 20 genera/10 families plus inspect color concentration. All counts conditional.',[G21,O21],['p4521_roster.py','p4521_capture.py','p4515_order.py','p4515_facts.py','p4521_views.py'])
