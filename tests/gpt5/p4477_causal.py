"""Frozen terminal head clamps and natural-gallery retrieval. Score target/identity separately."""
import p4477_predict as p,p4477_cuda as gpu
from p4477_predict import (n,r,BASE,need,read,save,check_write,file_sha,digest,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,floats,Counter,make,ci,center,f64)
from p4477_cuda import ARMS,I
ROOT=BASE/'causal';D=ROOT/'local';PF=ROOT/'preflight.json'
RULE=('Freeze P4477 forecasts, all 1360 questions regardless of answers. Terminal only. Mean-clamp by name/order '
 'B28/H6 A, B30/H5 B, H both. HZ restores own 9998 gated product downstream, no addressing by answer or ID. '
 'Base and self, dose matched projected roll and adjacent mean shift (RMS within 5% each block), natural adj. '
 'Compare identity winner after H to fixed opposite gallery, hs32 natural whitening and dense penalty frozen. '
 'Require H drop >=.05 beyond both roll & matched adjacent with positive paired 95% family lower for selective '
 'readout effect. All and same separately. Also centered 11 logit changes, first-choice losses, z response and '
 'overlap. For U9998 require H minus HZ projection onto H >=.05 lower>0; nor additivity nor storage implied. '
 'Check layer/dose matches, exact base/self states and scores first 15, HZ z restored. Prospective gates as '
 'predict plan. Family bootstrap, 4000 replicates seed4475. CUDA BF16 12GiB free RAM9GiB disk3GiB 2700s.')
def design():
    return make(__file__,'causal','P4477 去除两头个体差异对异名定位和颜色的因果检验',
       '两头夹到均值会比等强对照更大幅降低定位，且部分颜色响应经过 9998。',
       '固定候选库，分别核对首位、颜色、恢复 9998 与事前误伤预测。',RULE,p.data(),
       dict(seed=4440,pre=file_sha(p.D/'index.json'),natural=file_sha(n.D/'index.json'),arms=ARMS),
       ['p4477_natural.py','p4477_predict.py','p4477_cuda.py','p4476_cuda.py','p4474_rescue.py','p4476_causal.py'],
       True,list(range(28,41)),'Terminal-only, natural prefix and fixed hs32 gallery, first-token outcome.')
def prior():
    b.prior(p);b.prior(n)
    need(file_sha(p.D/'locked.npz')==read(p.D/'conclusion.json')['lock'] and read(n.D/'main_gate.json')['passed'],'lock')
def run(q,s):
    save(D/'questions.json',q);gpu.cuda(D,q,n.D,p.D)
    with threadpool_limits(limits=3):
        search=p.Search()
        x=np.load(D/'last32.npy',mmap_mode='r')
        out=np.stack([search.eval(f64(x[:,j])) for j in range(len(ARMS))],1)
        np.save(D/'lookup.npy',out)
def check(q,raw):
    need(q==read(D/'questions.json') and np.isfinite(raw).all(),'questions')
    for l in range(29,41):
        base=np.load(n.D/f'main_hs{l:02d}.npy',mmap_mode='r')[:,3]
        test=np.load(D/f'last{l}.npy',mmap_mode='r')
        for j in [0,1]:need(np.array_equal(base,test[:,j]),'state replay '+str(l))
    for j in [0,1]:need(np.array_equal(raw[:,j,:15],np.load(n.D/'main_base.npz')['scores'][:,:15]),'readout')
    doses={}
    for tag,l in [('A',28),('B',30)]:
        heads=np.load(D/f'block{l}.npz')
        target=np.load(p.D/'locked.npz')[tag][:,:128]
        for k in [tag,'H','HZ']:need(np.array_equal(heads['heads'][:,I[k]],target),'clamp')
        need(np.array_equal(heads['heads'][:,0],np.load(n.D/f'main_{l}.npz')['head'][:,:128]),'native')
        a=heads['dose'].astype(float);level=np.sqrt((a*a).mean(0))
        doses[tag]=dict(rms=level.tolist(),zeros=(a==0).sum(0).tolist())
        need((np.abs(level[2:]/level[0]-1)<.05).all() and (a[:,:2]>0).all(),'controls')
    z=np.load(D/'block34.npz')['z']
    need(np.array_equal(z[:,0],np.load(n.D/'main_B34.npz')['product'][:,9998]) and np.array_equal(z[:,0],z[:,I['HZ']]),'restore')
    return doses
def ratio(num,den,fam):
    _,idx=np.unique(fam,return_inverse=True)
    a=np.bincount(idx,weights=num);b=np.bincount(idx,weights=den)
    ids=np.random.default_rng(4475).integers(len(a),size=(4000,len(a)))
    return [float(a.sum()/max(1e-15,b.sum())),*np.quantile(a[ids].sum(1)/np.maximum(b[ids].sum(1),1e-15),[.025,.975]).tolist()]
def test_forecast(target,guess,simple,fam):
    norm=lambda y:(y*y).sum(1)
    den=norm(target);e=norm(target-guess);u=norm(target-simple)
    R=ratio(den-e,den,fam);gain=ratio(u-e,den,fam)
    return dict(R=R,simple=ratio(den-u,den,fam),gain=gain,passed=R[0]>.1 and gain[0]>=.05 and gain[1]>0)
def risk(m,failed,fam,scores):
    k=m.sum()//4
    def top(v):
        mask=np.zeros(len(m),bool)
        mask[np.flatnonzero(m)[np.argsort(v[m],kind='stable')[:k]]]=True
        return mask
    sets={k:top(v) for k,v in scores.items()}
    events=failed&m
    count={k:int((e&events).sum()) for k,e in sets.items()}
    gain=ratio((sets['pred'].astype(float)-sets['base'])*events,events,fam)
    return dict(n=int(m.sum()),k=int(k),events=int(events.sum()),hits=count,gain=gain,
        passed=bool(events.sum()>=20 and gain[0]>=.10 and gain[1]>0))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];num=len(rows);idx=np.arange(num)
    raw=np.load(D/'scores.npy');dose=check(q,raw)
    choices=b.color(raw.reshape(-1,16),q).reshape(num,-1)
    scores=center(raw);z=f64(np.load(D/'block34.npz')['z'])
    lookup=np.load(D/'lookup.npy');lock=dict(np.load(p.D/'locked.npz'))
    need(abs(lookup[:,0]-lock['natural']).max()<1e-10 and np.isfinite(lookup).all(),'gallery')
    target=idx//8*2+idx%2
    correct=(lookup>=lookup[idx,:,target][:,:,None]).sum(2)==1
    win=lookup.argmax(2)
    fam=np.array([u['family'] for u in rows]);same=np.array([u['panel']=='same' for u in rows])
    strict=np.array([v['strict'] for v in lines(n.D) if v['stage']=='main'])
    changed=choices!=choices[:,0,None]
    h=I['H'];hz=I['HZ'];diff=scores-scores[:,0:1];old=correct[:,0];fail=old&~correct[:,h]
    new=win[:,h];actual=np.c_[diff[:,h],z[:,h]-z[:,0]]
    split={'all':same|~same,'same':same,'diff':~same,'newfamily':np.array([x['newfamily'] for x in rows])}
    report=dict(dose=dose);stats=[]
    for label,m in split.items():
        family=fam[m]
        v=report[label]=dict(n=int(m.sum()),families=len(set(family)),strict=int(strict[m].sum()))
        for j,a in enumerate(ARMS):
            u=diff[m,j]
            current=correct[:,j]
            loss=ci((old.astype(float)-current)[m],family)
            contrast=ci((current.astype(float)-correct[:,h])[m],family)
            w=dict(group=label,arm=a,n=v['n'],first=int(current[m].sum()),miss=int((m&old&~current).sum()),
                recovered=int((m&~old&current).sum()),drop=loss[0],vsH=contrast[0],low=contrast[1],high=contrast[2],
                changed=int((m&changed[:,j]).sum()),lost=int((m&changed[:,j]&strict).sum()),
                first_joint=int((m&old&~current&changed[:,j]).sum()),rms=float(np.sqrt((u*u).sum(1).mean())))
            v[a]=w;stats.append(w)
        v['specific']=all(v[k]['vsH']>=.05 and v[k]['low']>0 for k in ['roll','matched'])
        e=diff[m,h];res=e-diff[m,hz]
        v['path']=ratio((e*res).sum(1),(e*e).sum(1),family)
        v['path_pass']=v['path'][0]>=.05 and v['path'][1]>0
        v['rescued']=int((m&strict&changed[:,h]&~changed[:,hz]).sum())
        v['induced']=int((m&strict&~changed[:,h]&changed[:,hz]).sum())
        for key,cut in [('color',slice(0,11)),('product',slice(11,None))]:
            v[key]=test_forecast(actual[m,cut],lock['prediction'][m,cut],lock['simple'][m,cut],family)
        baseline=lock['nowNext']==new;guess=lock['guessNext']==new;condition=m&fail
        gain=ratio((guess.astype(float)-baseline)*condition,condition,fam)
        v['wrong']=dict(n=int(condition.sum()),runner=int((condition&baseline).sum()),guess=int((condition&guess).sum()),
            gain=gain,passed=bool(condition.sum()>=20 and gain[0]>=.10 and gain[1]>0))
        v['color_risk']=risk(m&lock['eligible'],changed[:,h],fam,
            dict(pred=lock['ridgeRisk'],base=lock['baseRisk'],simple=lock['scaledRisk']))
        v['identity_risk']=risk(m&old,fail,fam,dict(pred=lock['guessGap'],base=lock['nowGap']))
    table=[]
    def alias(i,candidate):
        j=int(candidate)
        return rows[(j//2)*8+(3-((i%8)//2))*2+j%2]['noun']
    for i,x in enumerate(rows):
        table.append(dict(id=x['case_id'],noun=x['noun'],panel=x['panel'],family=x['family'],strict=bool(strict[i]),
            expected=alias(i,target[i]),natural=alias(i,win[i,0]),H=alias(i,new[i]),runner=alias(i,lock['nowNext'][i]),
            guess=alias(i,lock['guessNext'][i]),failure=bool(fail[i]),name_first=correct[i].tolist(),
            base=int(choices[i,0]),answers=choices[i].tolist(),z=z[i].tolist(),delta=actual[i].tolist(),pred=lock['prediction'][i].tolist()))
    return report,table,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,3)
