"""P4540 follow-up. Common vs different changes on fixed P4534 color pairs, no additional forward."""
from p4540_stats import *
ROOT40=R/'pairs'
INFO=dict(status='Secondary after seeing opposite primary and pilot effects. Descriptive only. Retain all items independent of reference success. Zero ties fail. P4534 fixed reference axis: same hue vs white or white vs yellow. Matched C and D deltas; all 11 centered response shifts split into common and opposite. No additional selection of heads, layers or direction.',
    signal='For every species evaluate the main registration and prompt-order stratification. Paired responses also on every fixed original primary and same pair, weighting by genus. Compare directional and true exact change, same-color damage and 9998 mediation. Joint correctness uses original 11-way top and original first tokens separately. True exchange is not inferred from aggregate gain.',
    extra='Contrast intact and inhibited switches, score shifts, numeric matching of actual rescue vector, counts by direction. No claim of permanent editing or prevalence in a new family.')
def run40(write):
    X=getdata('eval');m=X['meta'];p=X['p'];ok=X['ok'];L=X['L'];g=m['gold'];D=X['D'];T=X['token']
    H=X['detail'];P=meta()[2];lookup={int(v):i for i,v in enumerate(m['qid'])}
    scores=L-L.mean(2,keepdims=True)
    answer=X['win'];paired=[];cases=[];split=[];arms=['F','H','H28','H30','Z','H_self','H_N','N9998','randH','rollH']
    note=dict(provenance=p['provenance'],design=INFO,script=sha(Path(__file__)),eval=sha(X['d']/'index.json'))
    for scope in ['primary','same']:
        tr=P['pair'][P['scope_'+scope]]
        A=np.vectorize(lookup.__getitem__)(P['U'][tr])
        family=P['family'][tr[:,0]];genus=P['gen'][tr[:,0]]
        c=P['gold'][tr[:,0]];d=P['gold'][tr[:,1]]
        if scope=='same':d=np.where(c==9,10,9)
        require((c!=d).all() and len(tr)==(4308 if scope=='primary'else 3208),'scope')
        K=np.arange(len(tr))
        for name in arms:
            h=ARMS.index(name);rhs=scores[A,h]-scores[A,0]
            gap=rhs[K,:,:,:,c]-rhs[K,:,:,:,d]
            f=gap[:,0];u=gap[:,1]
            common=((rhs[:,0]+rhs[:,1])**2).sum(-1)/2
            distinct=((rhs[:,0]-rhs[:,1])**2).sum(-1)/2
            require(np.allclose(common+distinct,(rhs**2).sum((1,4))),'orthogonality')
            a,b=A.transpose(1,0,2,3)
            def Dval(j):
                return L[a,j][K,:,:,c]-L[a,j][K,:,:,d]-L[b,j][K,:,:,c]+L[b,j][K,:,:,d]
            orig=Dval(0);final=Dval(h)
            require(np.allclose(final-orig,f-u),'deltas')
            correct=ok[A,h];first=T[A,h]==g[A];base=ok[A,0]
            agree=correct.all((1,2,3));abs0=base.all((1,2,3))
            flags=dict(joint=agree,jointFirst=first.all((1,2,3)),lost=abs0&~agree,added=~abs0&agree,
                bothNP=correct[:,:,0,0].all(1),positiveD=(final>1.e-7).all((1,2)),positiveGain=((final>1.e-7)&(orig<=1.e-7)).mean((1,2)),
                deltaC=((f+u)/2).mean((1,2)),deltaD=(f-u).mean((1,2)),absoluteC=(np.abs(f+u)/2).mean((1,2)),
                absoluteD=np.abs(f-u).mean((1,2)),common=common.mean((1,2)),different=distinct.mean((1,2)))
            w=boot(np.stack(list(flags.values()),1),family,genus)
            row=dict(scope=scope,arm=name,pairs=len(tr),bothAll=int(agree.sum()),firstAll=int(flags['jointFirst'].sum()),
                lost=int(flags['lost'].sum()),added=int(flags['added'].sum()),bothNP=int(flags['bothNP'].sum()),positiveD=int(flags['positiveD'].sum()))
            for label,vals in zip(flags,w):row[label+'Genus']=vals[0];row[label+'Lo']=vals[1];row[label+'Hi']=vals[2]
            row['commonFraction']=row['commonGenus']/(row['commonGenus']+row['differentGenus']) if h else ''
            paired.append(row)
    for key,mask in [('NP',m['primary']),('PN',np.isin(m['subject'],m['subject'][m['primary']])&(m['register']==0)&(m['order']==1))]:
        for v,sub in [('all',mask),('white',mask&(g==9)),('nonwhite',mask&(g!=9))]:
            for name in arms:
                t=ARMS.index(name);idx=np.flatnonzero(sub)
                base=answer[idx,0];full=answer[idx,1];a=answer[idx,t];right=ok[idx,t]
                loss=ok[idx,0]&~ok[idx,1];gain=~ok[idx,0]&ok[idx,1]
                N=(base!=full)
                vals=dict(order=key,subset=v,arm=name,n=len(idx),right=int(right.sum()),
                  white=int(sum(a==9)),newWhite=int(sum((base!=9)&(a==9))),lostWhite=int(sum((base==9)&(a!=9))),
                  headChanges=int(N.sum()),rescuedChoice=int(sum(N&(a==base))),newDeviation=int(sum(~N&(a!=base))),
                  headLoss=int(loss.sum()),regained=int(sum(loss&right)),headGain=int(gain.sum()),lostGain=int(sum(gain&~right)),
                  changed9998=float(np.abs(H['L34_0'][idx,t]-H['L34_0'][idx,0]).mean()))
                cases.append(vals)
    donor=np.array(p['donors']);z=interaction(X)
    ind=np.arange(len(g));s=(m['register']<2)&same(X)&(ind<donor[:,5]);a=ind[s];b=donor[s,5]
    require(np.array_equal(donor[b,5],a),'bidirectional')
    ratio=np.linalg.norm(np.stack([H[f'L{k}_3']for k in Z],1),axis=1)
    passdose=(np.minimum(ratio[:,1],ratio[:,2])>1e-6)&(np.maximum(ratio[:,1],ratio[:,2])<=1.05*np.minimum(ratio[:,1],ratio[:,2]))
    for i,j in zip(a,b):
        split.append(dict(a=m['code'][i],b=m['code'][j],family=m['family'][i],genus=m['genus'][i],A=m['qid'][i],B=m['qid'][j],
            reg=m['register'][i],order=m['order'][i],ownA=D[i,1]-D[i,13],ownB=D[j,1]-D[j,13],
            altVsPeerA=z[i],altVsPeerB=z[j],both=z[i]>.10 and z[j]>.10,bothDose=passdose[i]and passdose[j]))
    both=(z[a]>.1)&(z[b]>.1);match=passdose[a]&passdose[b]
    key=np.minimum(m['subject'][a],m['subject'][b]);names,ct=np.unique(key,return_counts=True)
    require(len(names)==358 and np.all(ct==4),'pairs')
    note.update(pairs=len(names),slices=len(a),bothInSlice=int(both.sum()),matchedSlices=int(match.sum()),
        bothAndMatched=int((match&both).sum()),bothAll=sum(bool(both[key==k].all())for k in names),matchedAll=sum(bool(match[key==k].all())for k in names))
    if write:
        ROOT40.mkdir(exist_ok=False)
        save(ROOT40/'summary.json',note)
    else:require(note==read(ROOT40/'summary.json'),'note')
    for file,rows in [('selection',paired),('switches',cases),('bidirectional',split)]:
        csvfile=ROOT40/(file+'.csv')
        if write:tables(csvfile,rows)
        else:
            with csvfile.open(encoding='utf-8-sig',newline='')as fp:
                require(list(csv.DictReader(fp))==[{k:str(v)for k,v in row.items()}for row in rows],'table '+file)
    print(now(),write,note['pairs'],note['bothInSlice'],note['bothAll'],note['matchedAll'])
if __name__=='__main__':
    with threadpool_limits(limits=3):run40(sys.argv[1]=='local')
