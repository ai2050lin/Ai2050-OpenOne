"""Descriptive and paired family estimates for P4540. No parameter fitting."""
from p4540_check import *
COLORS=['black','blue','brown','gray','green','orange','pink','purple','red','white','yellow']
def stats40(run,write):
    X=getdata(run);p=X['p'];r=X['r'];m=X['meta'];n=len(r);out=R/run/'analysis'
    if write:
        require(not out.exists(),'occupied')
        out.mkdir()
    D=X['D'];L=X['L'];ok=X['ok'].astype(int);raw=X['token']==m['gold'][:,None];j=X['detail']
    hit=X['raw'];margin=L[:,:,9]-L[:,:,10]
    def aligned(keys):
        a=np.stack([j[k]for k in keys],1);return np.all(abs(a[:,:,0]-a[:,:,1])<=.05*a[:,:,0]+1.e-7,axis=1)
    rolls=[aligned([f'L{l}_0'for l in [28,30]])]+[aligned([f'L{l}_{k}' for l in Z])for k in [1,2]]
    dose=np.stack([j[f'L{l}_3']for l in Z],1)
    mag=np.linalg.norm(dose,axis=1)
    donorPair=(mag[:,1]>1.e-6)&(mag[:,2]>1.e-6)&(np.maximum(mag[:,1],mag[:,2])<=1.05*np.minimum(mag[:,1],mag[:,2]))
    eval0=p['mode']=='eval';s=np.arange(n)>=12
    eligible=np.ones(n,bool) if eval0 else s
    U=eligible&(m['register']<2);G=m['genus'];F=m['family']
    primary=m['primary'] if eval0 else s&(m['register']==0)
    alternate=np.isin(m['subject'],m['subject'][primary])&(m['register']==1)&(m['order']==0)
    sets={'primary':primary,'alias':alternate,'white':primary&(m['gold']==9),'nonwhite':primary&(m['gold']!=9),
          'allRegistered':U,'same':U&same(X),'doseH':primary&rolls[0],'doseZ':primary&rolls[1]}
    if eval0:
        sets.update(order2=U&(m['register']==0)&(m['order']==1)&np.isin(m['subject'],m['subject'][primary]),
                alias2=U&(m['register']==1)&(m['order']==1)&np.isin(m['subject'],m['subject'][primary]))
    def put(row,tag,x):
        for k,v in zip(['','Lo','Hi','SE'],x):row[tag+k]=float(v)
    overall=[];tests=[];rescue=[];jasmine=[];cross=[];byGenus=[]
    for group,b in sets.items():
        if b.sum()==0:continue
        alt=boot(np.stack([(ok[:,0]-ok[:,1]),(ok[:,9]-ok[:,1]),(ok[:,11]-ok[:,1]),D[:,1]-D[:,11],
            D[:,1]-D[:,9],D[:,1]-D[:,13],D[:,1]-D[:,25],D[:,1]-D[:,23],D[:,1]-D[:,24],
            D[:,1]-D[:,4],D[:,4]-D[:,10],D[:,4]-D[:,12],ok[:,10]-ok[:,4],ok[:,12]-ok[:,4],
            ok[:,0]-ok[:,8],margin[:,0]-margin[:,8],margin[:,0]-margin[:,1]],1)[b],F[b])
        for tag,bnd in zip(['dropH','dropH_vs_rand','dropH_vs_roll','D_H_minus_roll','D_H_minus_rand',
            'restoreOwn','restore9998','restoreWrong','restoreRandom','D_H_minus_Z','D_Z_minus_rand',
            'D_Z_minus_roll','dropZ_vs_rand','dropZ_vs_roll','drop9998','WYloss9998','WYlossH'],alt):
            rec=dict(group=group,metric=tag,n=int(b.sum()),families=len(set(F[b])))
            put(rec,'estimate',bnd);tests.append(rec)
        for t,arm in enumerate(ARMS):
            if t in (15,16,17,20,21,22,29,30):
                # Conditional donor comparisons use recovery.csv with explicit availability masks.
                continue
            ref=ok[b,0];after=ok[b,t];loss=int(sum(ref>after));gain=int(sum(ref<after))
            overall.append(dict(scope=group,arm=arm,n=len(ref),subjects=len(set(m['subject'][b])),base=int(ref.sum()),
                after=int(after.sum()),loss=loss,gain=gain,net=float((ref-after).mean()),flips=loss+gain,
                p_mc=float(binomtest(loss,loss+gain).pvalue)if gain+loss else 1.,
                groupChange=int(sum(X['win'][b,t]!=X['win'][b,0])),tokenCorrect=int(raw[b,t].sum()),tokenChange=int(sum(hit[b,t]!=hit[b,0])),
                distance=float(D[b,t].mean()),whiteYellow=float(margin[b,t].mean()),KL=float(X['kl'][b,t].mean())))
    def qstats(name,b,stats):
        if not b.any():return
        per=boot(np.stack(list(stats.values()),1)[b],F[b],G[b])
        for label,val in zip(stats,per):
            row=dict(group=name,metric=label,n=int(b.sum()),species=len(set(m['subject'][b])),genera=len(set(G[b])),families=len(set(F[b])))
            put(row,'value',val);rescue.append(row)
    valid=(D[:,1]>=.1);den=np.maximum(.1,D[:,1])
    stats=dict(distance=D[:,1],own=D[:,1]-D[:,13],ownRel=(D[:,1]-D[:,13])/den,ownWin=(D[:,1]>D[:,13]),
        overWrong=D[:,23]-D[:,13],overRandom=D[:,24]-D[:,13],single31=D[:,1]-D[:,26],single32=D[:,1]-D[:,27],
        single33=D[:,1]-D[:,28],late9998=D[:,1]-D[:,25],late9998Rel=(D[:,1]-D[:,25])/den)
    for name,b in [('main',primary),('mainReliable',primary&valid),('all',U),('matched',U&valid&rolls[2])]:
        qstats(name,b,stats)
    peer=same(X)&U
    stat2=dict(alt=D[:,1]-D[:,14],peer=D[:,1]-D[:,15],diffBlocked=D[:,15]-D[:,14],diffClean=D[:,20]-D[:,19],
        interaction=interaction(X),peerSameRegister=D[:,1]-D[:,29],own=D[:,1]-D[:,13],
        ratio=(D[:,1]-D[:,13])/den,doseAlt=mag[:,1],dosePeer=mag[:,2])
    for name,b in [('peers',peer),('matchedPeers',peer&donorPair),('properPeers',peer&valid),
        ('bothRight',peer&(ok[:,0]==1)&(ok[np.maximum(0,np.array(p['donors'])[:,5]),0]==1)),
        ('A',peer&(m['subject']<m['partner'])),('B',peer&(m['subject']>m['partner'])),
        ('NP',peer&(m['order']==0)),('PN',peer&(m['order']==1)),('taxon',peer&(m['register']==0)),('alias',peer&(m['register']==1))]:
        qstats(name,b,stat2)
    for k,key in [(3,'otherHue'),(4,'farSameHue')]:
        b=U&(np.array(p['donors'])[:,k]>=0)
        qstats(key,b,dict(benefit=D[:,1]-D[:,13+k],interaction=D[:,13+k]-D[:,14]-D[:,18+k]+D[:,19]))
    z=interaction(X)
    for g in sorted(set(G[peer])):
        b=peer&(G==g)
        byGenus.append(dict(genus=g,n=int(b.sum()),interaction=float(z[b].mean()),own=float((D[b,1]-D[b,13]).mean())))
    # C/D for both registered directions. Do not conflate same-color sign with accuracy.
    coord=j['selector'];vocab=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    for t,arm in enumerate(ARMS):
        for a in range(0,12,2):
            b=a+1
            needed={16:3,21:3,17:4,22:4}.get(t,0)
            if any(p['donors'][i][needed]<0 for i in [a,b]):continue
            ma,mb=margin[a,t],margin[b,t]
            jasmine.append(dict(arm=arm,reg=m['register'][a],order=m['order'][a],A=m['qid'][a],B=m['qid'][b],
                tokenA=vocab.decode([int(X['V'][a,t,11])]),tokenB=vocab.decode([int(X['V'][b,t,11])]),
                tieA=hit[a,t]<0,tieB=hit[b,t]<0,whiteYellowA=ma,whiteYellowB=mb,C=(ma+mb)/2,D=ma-mb,
                addressA=coord[a,t,0]-coord[b,t,0],addressB=coord[b,t,1]-coord[a,t,1],distA=D[a,t],distB=D[b,t],
                nA=j['L34_0'][a,t],nB=j['L34_0'][b,t]))
    for i,v in enumerate(r):
        cross.append(dict(**v,eligible=bool(U[i]),peer=bool(peer[i]),fullMatched=bool(donorPair[i]and peer[i]),
           target=COLORS[v['gold']],firstBase=hit[i,0],firstH=hit[i,1],firstZ=hit[i,4],firstN=hit[i,8],
           hitBase=ok[i,0],hitH=ok[i,1],hitZ=ok[i,4],hitN=ok[i,8],H=D[i,1],own=D[i,1]-D[i,13],
           interaction=z[i]if peer[i]else '',doseH=rolls[0][i],doseZ=rolls[1][i],doseRepair=rolls[2][i]))
    mt=dict(provenance=p['provenance'],plan=X['ix']['plan'],code=sha(Path(__file__)),run=run,n=n,err=X['err'],
        aligned=[int(t.sum())for t in rolls],eligible=int(U.sum()),valid=int((valid&U).sum()),peer=int(peer.sum()),
        dosePeer=int((donorPair&peer).sum()),arms=ARMS,
        dataLimit='Exposed, primary binary per species. Family percentile intervals. Secondary descriptive. Missing donor fallbacks in raw arrays are not donor trials. No free text inference from first token.')
    if write:
        for name,rows in [('effects',overall),('contrasts',tests),('recovery',rescue),('jasmine',jasmine),('individual',cross),('by_genus',byGenus)]:
            tables(out/(name+'.csv'),rows)
        save(out/'summary.json',mt)
    else:
        require(mt==read(out/'summary.json'),'summary')
        import io
        for name,rows in [('effects',overall),('contrasts',tests),('recovery',rescue),('jasmine',jasmine),('individual',cross),('by_genus',byGenus)]:
            buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            require((out/(name+'.csv')).read_bytes()==buf.getvalue().encode('utf-8-sig'),'csv '+name)
    print(now(),run,write,mt['aligned'],mt['peer'],mt['dosePeer'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):stats40(sys.argv[1],sys.argv[2]=='local')
