"""Explicitly separate support, selected extremes and all eligible subjects."""
from p4517_base import *
EVENTS=['rescue','reverse','fail','retain','mixedWrong','mixedRight','unstable']
def matched17(q,log):
    m,z,full,base,alt,x=layout17();a=m['a'];y=m['y']
    c,top,w=split17(q,m,z,full,base)
    d={v['j']:v for v in prompts17(m)};length=np.array([len(d[i]['spans']['N'])for i in full[:,0,1]])
    al=defaultdict(list)
    for h,v in enumerate(m['alt']):al[v['j']].append(h)
    rows=[];summary=[];stats={}
    for j,v in enumerate(a):
        if j%125==0:log('species',j,616)
        b0=base[j,0];ix=full[j,0];ix2=ix[[1,4]];h=al[j]
        yes=w[alt[h]]==y[j];other=w[full[j,1]];peak=top[j]
        # Relative to the strongest alternative at each boundary, never a fixed convenient distractor.
        old=margin17(z[b0,:11],y[j]);new=margin17(z[ix2,:11],y[j])
        peer=[k for k,u in enumerate(a)if k!=j and group16(m,k)==group16(m,j) and y[k]==y[j]]
        other_class={'rescue':'fail','reverse':'retain'}.get(c[j],'')
        want=[k for k in peer if c[k]==other_class]
        exact=[k for k in want if length[k]==length[j]]
        near=[k for k in want if abs(int(length[k]-length[j]))<=1]
        r=dict(taxon=v['taxon'],common=v['common'],family=v['family'],genus=v['genus'],strict=v['strict'],group=str(c[j]),gold=inv.HUES[y[j]],tokens=int(length[j]),
               bare=names16(w[b0]),full=names16(w[ix]),commonTops=names16(other),commonHits=int((other==y[j]).sum()),nAliases=len(h),aliasHits=int(yes.sum()),
               allAliases=bool(len(h) and yes.all()),aliasNames='|'.join(m['alt'][k]['name']for k in h),
               sameGold=len(peer),comparators=len(want),exact=len(exact),near=len(near),matches='|'.join(a[k]['taxon']for k in near),
               equalLengthPeer=len([k for k in peer if length[j]==length[k]]))
        for f,key in enumerate(['NP','PN']):
            r[key+'BaseMargin']=float(old[f]);r[key+'FullMargin']=float(new[f])
            sign=1 if c[j] in ['rescue','fail','mixedWrong'] else -1
            u=margin17(x[:,ix2[f],3],y[j])*sign
            r[key+'From']=crossing17(u)
            for l in [20,25,27,30,32,34,35,37,39,40]:r[key+str(l)]=float(u[l]*sign)
        rows.append(r)
    for k in EVENTS:
        sub=[r for r in rows if r['group']==k]
        s=dict(group=k,species=len(sub),families=len({r['family'] for r in sub}),genera=len({r['genus']for r in sub}),
            strict=sum(r['strict']for r in sub),peers=sum(r['sameGold']>0 for r in sub),controls=sum(r['comparators']>0 for r in sub),
            exact=sum(r['exact']>0 for r in sub),near=sum(r['near']>0 for r in sub),commonAll=sum(r['commonHits']==5 for r in sub),
            aliases=sum(r['nAliases']>0 for r in sub),aliasAll=sum(r['allAliases']for r in sub),both=sum(r['allAliases'] and r['commonHits']==5 for r in sub))
        summary.append(s);stats[k]=s
    return dict(categories=stats,eligible=stats['rescue']['exact']>=20 and stats['reverse']['exact']>=20),rows,summary
if __name__=='__main__':stage17(A17,matched17,dict(
    goal='Validate P4516 event cases before treating matched controls as informative. Full-vocab stable bare genus in NP and PN, full Latin in all 5 correct or all 5 valid wrong. Reuse 616, no new labels, preserve mixed failures. Report original common name and all available additional aliases separately. Repeated names are not new entities. Alias absence is missing, not an observed failure.',
    matched='For rescue use same family, genus, reference and token count with stable failed full answer. For reverse use stable retained correct. Near within 1 token diagnostic, no fallback or match imputation. >=20 exact genera per side and >=10 families or no generalization. Baseline logits identical within genus/form. Outcome-matched subset for explanation, not predictive tests. Earliest sustained positive margin for correctors or negative for reverse against all 10 alternative groups on answer-position lens only. No onset/cause interpretation.',budget='CPU 900s 128MiB'))
