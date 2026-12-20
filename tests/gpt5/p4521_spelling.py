"""Post hoc third-name robustness. Stratify by retained epithet and shared changed genus."""
from p4521_alias import *
S21=ROOT21/'spelling'
def spell21(q,log):
    m,z,f,p,h,tr,te=data21()
    bank=np.load(V21/'local/panel.npz')
    roster=m['alt'];a=m['a']
    primary=bank['x'][:,0];Y=zero16(z[channels16(m)[2],:11].astype(float))
    alpha=book(A21)['scales']['science_syn'];scale=book(A21)['scales']['both_syn']
    groups=defaultdict(list)
    for k,r in enumerate(roster):
        if r['kind']=='syn' and r['j'] in te:groups[r['j']].append(k)
    def epi(j,k):return a[j]['taxon'].split()[1]==roster[k]['name'].split()[1]
    def genus(k):return roster[k]['name'].split()[0]
    def lex(j,k):
        x,y=[{s[n:n+3]for n in range(len(s)-2)}for s in [a[j]['taxon'].lower(),roster[k]['name'].lower()]]
        return len(x&y)/np.sqrt(len(x)*len(y))
    pairs=pairing21(m,[j for j in te if groups[j]])
    cases=[];stats=defaultdict(list);ix=defaultdict(list)
    for u,v in pairs:
        scores=defaultdict(list)
        A=(primary[u]-primary[v])[None];B=(bank['x'][u]-bank['x'][v]).mean(0)[None]
        for r,s in itertools.product(groups[u],groups[v]):
            changed=genus(r)!=a[u]['genus']and genus(s)!=a[v]['genus']
            both=epi(u,r) and epi(v,s);neither=not epi(u,r) and not epi(v,s)
            shift=genus(r)==genus(s)
            tags=['all']
            if changed:
                tags.append('changed')
                tags.append('changed_sameNewGenus'if shift else 'changed_distinctNewGenus')
                tags.append('changed_keptBoth'if both else 'changed_notBoth')
                if neither:tags.append('changed_keptNone')
                if both and shift:tags.append('changed_both_sameNew')
            if genus(r)==genus(s)==a[u]['genus']:tags.append('unchanged')
            t=(Y[r]-Y[s])[None]
            values=cache21(A,t)[0];extra0=cache21(B,t)[0]
            # Relative-label direction accuracy counted on different-reference pairs only.
            if m['y'][u]!=m['y'][v]:
                gold=m['y'][u],m['y'][v]
                truth=float((t[...,gold[0]]>t[...,gold[1]]).mean())
            else:truth=-1
            vec=np.r_[values,extra0[2:],(lex(u,r)+lex(v,s))*.5,truth]
            cases.append(dict(family=a[u]['family'],genus=a[u]['genus'],A=a[u]['taxon'],B=a[v]['taxon'],
                altA=roster[r]['name'],altB=roster[s]['name'],tags='|'.join(tags),lex=vec[6],ref=truth,
                sourceSq=vec[0],targetSq=vec[1],dot=vec[2],meanSq=vec[3]))
            for label in tags:scores[label].append(vec)
        for key,values in scores.items():
            stats[key].append(np.mean(values,0));ix[key].append([u,v])
    common=sorted(set(map(tuple,ix['changed']))&set(map(tuple,ix['unchanged'])))
    for key in ['changed','unchanged']:
        if common:
            src0=dict(zip(map(tuple,ix[key]),stats[key]));ix[key+'_matched']=common
            stats[key+'_matched']=[src0[k]for k in common]
    summary=[]
    for key,vals in stats.items():
        pairs0=np.array(ix[key]);v=np.stack(vals);D,num=dist21(m,pairs0,v)
        row=dict(scope=key,**num)
        for label,y in [('R',(2*alpha*D[:,2]-alpha**2*D[:,3])/D[:,1]),('both',(2*scale*D[:,4]-scale**2*D[:,5])/D[:,1]),
           ('shared',2*D[:,2]/(D[:,0]+D[:,1])),('lex',D[:,6])]:ci21(row,label,y)
        select=v[:,7]>=0;row['different']=int(select.sum())
        row['right']=dist21(m,pairs0[select],v[select,7:8])[0][0,0]if select.any()else ''
        summary.append(row)
    log('third names',1,1)
    return dict(matched=len(common),scale=alpha,limit='After observing alias split. Each full alternate-name combination scored before averaging per original pair, so R differs from the alias-mean target. Name length, species and source confounds remain. No full-name semantics inferred.'),cases,summary
if __name__=='__main__':
    stage21(S21,spell21,'Post hoc after changed vs same genus discrepancy. Hold discovery alpha fixed. Predict each full alternate name separately. Within original pair average all applicable replacement combinations before genus. Separate retaining second Latin word, replacing both with same genus and different genus. Compare only eligible original pairs for matched check. No inference with <20 genera or <10 families.',[A21,V21],['p4521_alias.py','p4521_views.py'])
