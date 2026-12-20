"""Post-screen robustness: same-species controls and within-an-identical-genus-transition contrasts."""
import itertools
from p4516_data import *
M16=ROOT16/'matched'
def matched16(q,log):
    m=layout16();a=m['a'];y=m['y'];z,full,base,alt=ledger16(m)
    f=w=winner15(z,q);sc=zero16(z[:,:11].astype(float))
    bins=defaultdict(lambda:[[],[]]);switch=defaultdict(dict)
    for h,x in enumerate(m['alt']):
        if x['kind']!='syn':continue
        j=x['j'];different=x['sameGenus']=='False';bins[j][int(different)].append(h)
        if different and x['name'].split()[1]==x['taxon'].split()[1]:
            key=group16(m,j)+(x['name'].split()[0],)
            need(j not in switch[key],'same key');switch[key][j]=h
    selected=[j for j,(s,t) in bins.items()if s and t]
    rows=[]
    def record(j):
        s,t=bins[j];orig=full[j,0]
        def metrics(ii):
            ans=f[alt[ii]]
            acc=float((ans==y[j]).mean())
            stable=float(((ans==f[orig])&(ans>=0)).mean())
            return acc,stable
        x,p=metrics(s);u,r=metrics(t)
        rows.append(dict(taxon=a[j]['taxon'],family=a[j]['family'],genus=a[j]['genus'],same=len(s),changed=len(t),sameAccuracy=x,changedAccuracy=u,sameAgreement=p,changedAgreement=r))
        return x,u,x-u,p,r,p-r
    within=summarize16(a,selected,record)
    log('same subject',1,3)
    def result16(g):
        targets=defaultdict(dict)
        for h,j in g.items():targets[h]=sc[alt[j,[1,4]]]
        pairs=list(itertools.combinations(sorted(g),2))
        old=np.stack([sc[full[j,0,[1,4]]]-sc[full[k,0,[1,4]]] for j,k in pairs])
        new=np.stack([targets[j]-targets[k] for j,k in pairs])
        use=np.array([y[j]!=y[k] for j,k in pairs])
        def sign(x):
            b0=np.array([x[i,:,y[j]]-x[i,:,y[k]] for i,(j,k) in enumerate(pairs) if use[i]])
            return float((.5+.5*np.sign(b0)).mean()) if use.any() else None
        return dict(n=len(g),pairs=len(pairs),different=int(use.sum()),old=sign(old),new=sign(new),
             old2=float((old*old).mean()),new2=float((new*new).mean()),xy=float((old*new).mean()),cross=float((old*new[:,::-1]).mean()))
    pairs=[dict(family=k[0],genus=k[1],replacement=k[2],**result16(d))for k,d in sorted(switch.items()) if len(d)>1]
    def interval16(mask,key):
        group=defaultdict(list)
        for v in pairs:
            if mask(v):group[v['family'],v['genus']].append(v)
        vals=[];fam=[]
        for (family,_),items in group.items():
            fam.append(family)
            a0=np.mean([[v['old2'],v['new2'],v[key]]for v in items],0)
            vals.append(a0)
        t=np.stack(vals);draw=draw14(fam)
        v=draw@t;r=2*v[:,2]/(v[:,0]+v[:,1])
        return [float(r[0]),*np.quantile(r[1:],[.025,.975]).tolist()]
    log('rectangles',2,3)
    # Cases where generic answer alone is wrong in both orders, and cost of correcting it.
    tally={}
    for k,register in enumerate(['taxon','common']):
        for scope,fn in [('all',lambda j:True),('strict',lambda j:a[j]['strict'])]:
            counts=Counter()
            for j in range(len(a)):
                if not fn(j):continue
                before=f[base[j,k]];after=f[full[j,k]]
                stable=bool((before>=0).all() and before[0]==before[1])
                if not stable:counts['unstableBase']+=1;continue
                tag='correct' if before[0]==y[j] else 'wrong'
                counts[tag]+=1
                if (after==y[j]).all():counts[tag+'ToAllCorrect']+=1
                if ((after>=0)&(after!=y[j])).all():counts[tag+'ToAllWrong']+=1
            tally[scope+'_'+register]=dict(counts)
    info=dict(within=within,switches=len(pairs),genera=len(set(r['genus'] for r in pairs)),families=len(set(r['family'] for r in pairs)),
       mixed=sum(r['different']>0 for r in pairs),concordance=interval16(lambda r:True,'xy'),opposite=interval16(lambda r:True,'cross'),corrections=tally)
    return info,rows,pairs
if __name__=='__main__':stage16(M16,matched16,dict(question='Post hoc after behavior: do the unequal counts of aliases or subjects explain instability? Separate historical Latin binomials keeping vs changing genus among the exact same subjects. Average over aliases before genus, preserve misses, invalid tags cannot agree. Compare both truth and same-form agreement with original. No prompt frequency evidence.',
 geometry='For two species with exact same old to new genus switch and both epithets held, compare actual centered color-score differences, within NP and PN and opposite form. 2 sum dot/(sum of energies), equal weight per original genus after averaging pairs by transition. 4000 family bootstrap. Pair rank needs different colors and labels. Too few transitions or reference colors cannot validate cross-name binding.',
 rescue='Tally at species level on two selected baseline formats vs 5 full forms. Stable bare wrong -> perfect full and stable bare right -> all five valid and wrong. Unequal numbers of trials, diagnostic only, never call this correcting weights. CPU <=900s, 100MiB.'),[A16,G16,C16],['p4516_data.py','p4516_field.py'])
