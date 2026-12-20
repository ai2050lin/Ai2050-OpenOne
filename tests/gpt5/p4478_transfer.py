"""Evaluate the previously frozen comparisons, including wider negative pools and full dyads."""
import p4478_fresh as fresh
from p4478_fresh import (lock,fit,p,n,r,BASE,LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,Tokenizer,mat,nat,make)
ROOT=BASE/'transfer';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='615e58d700d040b579ef6caa7a1782dabb0c0887e746311086d916a33749a355'
RULE=('Analysis-only evaluation of exact P4478 fresh criteria; natural decisions and all 3552 main states included. '
 'No ad hoc label exclusion. Exact squared and product scores use signed underlying linear responses without clipping, '
 'only organ score clipped as registered. Full = four target flower views >=.50 and absolute <=.10 on ALL 3548 '
 'other rows. Report flower only, then all main fruit, then novel guards, then development organs. Family intervals '
 'on paired species and route wins, clean subset secondary. Direction ratings normalized at training. Conditional '
 'baseline gains against BOTH squared alternatives required. CPU 1800s 1GiB.')
def design():
    return make(__file__,'transfer','P4478 复核已锁定的改写题响应、保护和首个误触物种',
      '固定预算的极小化器在改写后仍占优，多层乘积可改善未见问题的联合保护。',
      '原始和仅校正试跑措辞平移分列，对每个目标检验全部 3548 个非目标响应。',
      RULE+fresh.RULE,fresh.data(),dict(seed=4475,ref=REF,lock=fresh.REF),['p4478_lock.py','p4478_fresh.py'],
      False,[28,30,34],'Fixed activation algebra on P4478 reworded frame and old P4477 model.')
def prior():
    need(read(fresh.PF)['plan_sha256']==REF and read(fresh.D/'main_gate.json')['passed'],'frozen')
    for mod in [fit,lock,fresh]:b.prior(mod)
def partscore():
    side=np.load(lock.D/'part.npz')
    v=f64(np.load(fresh.D/'main_hs28.npy',mmap_mode='r')[:,3])
    return np.clip(v@side['w']-side['offset'],0.,1.)
def endpoint(tag):return np.load(fit.D/(tag+'.npy'),mmap_mode='r')
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,1800);log('start',0,7)
    alpha=partscore();np.save(D/'part.npy',alpha)
    for (k,x),(_,old),(_,pilot) in zip(fit.kernels(fresh.D),fit.kernels(n.D,'pilot'),fit.kernels(fresh.D,'pilot'),strict=True):
        need(x.shape==(3552,5120) and len(old)==64 and len(pilot)==128,'field')
        offset=pilot[:64].mean(0)-old.mean(0)
        for tag in [k]+(['Target','Minimax','Match'] if k=='Z' else []):
            key=endpoint(tag)
            np.savez(D/(tag+'.npz'),scores=key@x.T,bias=key@offset)
        log(k,{'L28':1,'L30':2,'Z':6}[k],7)
    log('done',7,7)
def methods(corrected):
    values={}
    for k in ['Target','Minimax','Match','L28','L30','Z']:
        f=np.load(D/(k+'.npz'));x=f['scores']
        if corrected:x-=f['bias'][:,None]
        yield k,x
        if k in ['L28','L30','Z']:values[k]=x
    a,h,z=[values[k] for k in ['L28','L30','Z']]
    part=np.load(D/'part.npy')
    for k,x in [('Mean',(a+z)/2),('Z2',z*z),('L282',a*a),('Prod',a*z),('L30Prod',h*z)]:
        yield k,x;yield 'P'+k,part[None]*x
def rates(x):
    idx=np.arange(340)
    flowers=x[:,:1360].reshape(340,340,4);peak=abs(flowers).max(2)
    own=flowers[idx,idx].min(1)
    peak[idx,idx]=0.
    fruit=abs(x[:,1360:2720]).reshape(340,340,4).max(2)
    spill=peak.max(1)
    fr=fruit.max(1);unknown=abs(x[:,2720:3232]).max(1);rep=abs(x[:,3232:]).max(1)
    target=own>=.5;birth=target&(spill<=.1)
    part=birth&(fr<=.1);outside=part&(unknown<=.1);ok=outside&(rep<=.1)
    return dict(own=own,spill=spill,worst=peak.argmax(1),same_plant=fruit[idx,idx],fruit=fr,guards=unknown,repeat=rep,
        target=target,protected=spill<=.1,flower=birth,self_ok=birth&(fruit[idx,idx]<=.1),part=part,novel=outside,full=ok),peak
def agreement(winners,hits,correct,fam):
    output={}
    for k,v in winners.items():
        ok=(v==correct)&hits
        output[k]=dict(n=int(ok.sum()),gain=None)
        if k!='pressure' and hits.any():
            output[k]['gain']=ci(((winners['pressure']==correct).astype(float)-(v==correct))[hits],fam[hits])
    passed=bool(hits.sum()>=20 and all(output[k]['gain'][0]>.10 and output[k]['gain'][1]>0 for k in output if k!='pressure'))
    return dict(n=int(hits.sum()),methods=output,passed=passed)
def event(peak,raw,fam,labels):
    allr={};i=np.arange(len(peak))
    for tag,m in [('all',i[:,None]!=i),('same_reference',(i[:,None]!=i)&(labels[:,None]==labels))]:
        v=np.where(m,peak,0)
        winners={}
        for name,x in raw.items():
            t=np.where(m,x,0);j=t.argmax(1);j[t.max(1)<=0]=-1;winners[name]=j
        allr[tag]=agreement(winners,v.max(1)>.1,v.argmax(1),fam)
    return allr
def gains(z,h,m,group):
    delta=(z.astype(float)-h)[m]
    a=ci(delta,group[m]);return dict(values=a,pass5=bool(a[0]>=.05 and a[1]>0))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=[v for v in q['cases'] if v['stage']=='main'];sample=rows[:1360:4]
    names=[v['taxon'] for v in sample]
    need(names==read(lock.D/'names.json') and all(v['field']=='flower' for v in rows[:1360]) and
        all(v['field']=='fruit' for v in rows[1360:2720]),'order')
    need(all(v['set']=='guards' for v in rows[2720:3232]) and all(v['set']=='repeat' for v in rows[3232:]),'controls')
    same=np.array([x['panel']=='same' for x in sample]);fam=np.array([v['family'] for v in sample])
    gold=np.array([v['gold'] for v in sample]);anchors=read(fit.D/'anchors.json')
    matched=np.array(anchors['pick'])==np.arange(340)
    clean=np.repeat(r.ident.info(p.data())[2],2);unseen=np.repeat([v['newfamily'] for v in p.data()['cases'][::8]],2)
    groups=dict(all=same|~same,same=same,diff=~same,clean=clean,newfamily=unseen,aliasOK=matched,aliasFail=~matched)
    rep={};stats=[];table=[];pred=dict(np.load(lock.D/'risks.npz'))
    probe=np.load(D/'part.npy')
    for grp in ['main','guards','repeat']:
        m=np.array([x['set']==grp for x in rows]);flower=np.array([x['field']=='flower' for x in rows])
        rep[grp]=dict(n=int(m.sum()),part_correct=int(((probe>=.5)==flower)[m].sum()),
           flower_mean=float(probe[m&flower].mean()),fruit_mean=float(probe[m&~flower].mean()))
    for cal in [False,True]:
        compare={}
        for key,x in methods(cal):
            need(np.isfinite(x).all(),'finite')
            for j,mode in enumerate(['supplied','auto']):
                z,peak=rates(x[j*340:(j+1)*340])
                name=mode+'_'+key;compare[name]=z
                if not cal and key=='Minimax' and j==0:rep['risk']=event(peak,pred,fam,gold)
                for g,m in groups.items():
                    act=m.reshape(-1,2).all(1)
                    out=dict(cal=cal,mode=mode,method=key,group=g,n=int(m.sum()),
                        **{k:int(z[k][m].sum()) for k in ['target','protected','flower','self_ok','part','novel','full']},
                        med_own=float(np.median(z['own'][m])),med_spill=float(np.median(z['spill'][m])),
                        med_fruit=float(np.median(z['same_plant'][m])),med_guard=float(np.median(z['guards'][m])),
                        dyads=int(z['full'].reshape(-1,2).all(1)[act].sum()),eligible_pairs=int(act.sum()))
                    stats.append(out)
                for i,v in enumerate(sample):
                    table.append(dict(cal=cal,mode=mode,method=key,taxon=v['taxon'],panel=v['panel'],family=v['family'],
                        inferred=anchors['common'][anchors['pick'][i]],alias_ok=bool(matched[i]),
                        worst_name=names[z['worst'][i]],**{k:a[i].item() for k,a in z.items()}))
        for mode in ['supplied','auto']:
            m=groups['all'];get=lambda k:compare[mode+'_'+k]
            v=rep[mode+('_adjusted' if cal else '_raw')]={}
            for base in ['Match','Z']:
                v['Minimax_vs_'+base]=gains(get('Minimax')['flower'],get(base)['flower'],m,fam)
            for base in ['PZ2','PL282','Prod','PMean']:
                v['PProd_vs_'+base]=gains(get('PProd')['full'],get(base)['full'],m,fam)
            v['same_pairs']=int(get('PProd')['full'][same].reshape(-1,2).all(1).sum())
            v['conditional_pass']=bool(v['same_pairs']>=.25*85 and all(v['PProd_vs_'+k]['pass5'] for k in ['PZ2','PL282']))
    return rep,table,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
