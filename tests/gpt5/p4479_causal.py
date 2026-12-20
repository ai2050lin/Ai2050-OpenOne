"""Prospective role blocks and same-plant donor interventions, P4478 main sentence exposure."""
import p4479_predict as pred, p4479_cuda as gpu, p4477_causal as prev
from p4479_predict import (paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE,LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,Tokenizer,mat,nat,make,dataset,HEAD,base,center)
from p4479_cuda import ARMS,I
ROOT=BASE/'causal';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='f83a9dcdc0fef523e27381f600866fa02b99e23df3e54ebc1b7bc7b8b8eefe03'
RULE=('All 680 paired cases P4478 sentence. At answer pre-O remove V only from name or explicit part on A B28/H6 '
 'and/or B B30/H5; no renormalization, Q re-evaluated. Controls projected shift rolled, same-dose adjacent-head '
 'natural role write, measured RMS within 5% for use; otherwise withhold affected contrast. Restore B34/9998 '
 'z vs norm-matched roll and gate or up alone; transplant only disturbed z. Base/self must reproduce 12 terminal '
 'states and first 15 scores, equality of natural upstream arms before restoration. N selective if supplied-name '
 'ungated B34 X identity top-1 declines >=.05 more than BOTH controls, paired family 95% lower positive. Report '
 'strict original flower first losses and losses recovered vs newly introduced. Z participation if H-HZ alignment '
 'with H over H energy >=.05 beyond rolled with positive lower. Secondary on P, split names and organ. '
 'Matched opposite-organ same name, only explicit organ tokens differ. Separate replace K or V from name span '
 'or organ, both, all remaining positions including self, and complete opposite terminal heads. Main donor '
 'contrast: bothN beats bothP for alignment with centered 11-score natural organ change by .05 with family '
 'lower >0. Note unequal strengths. 9998 restore for bothN and whole; conditional projections, not causal '
 'fractions. Precheck raw X name score uses true supplied alias dictionary as diagnostic only. No weight changes, '
 'first step only. CUDA BF16 12GiB free RAM9GiB disk 1GiB time2700s. 4000 family resamples seed4475. '
 'Forecast evaluation as frozen below. ')
def design():
    q=dataset(sent);gpu.alignment(q['cases'])
    plan,_,s=make(__file__,'causal','P4479 同色植物花果的末位物名、部位阻断与第 9998 单元恢复',
        '花果条件可经物名位置传到两头，物种定位和共享颜色输出受不同通路影响。',
        '同一物种仅换部位，在真实键值层分别交换物名和部位来源，另做双头阻断和门控恢复。',
        RULE+pred.RULE,q,dict(arms=ARMS,seed=4440,parent=REF,forecast=file_sha(pred.D/'locked.npz')),
        pred.EXTRA+['p4479_predict.py','p4479_cuda.py'],True,list(range(28,41)),
        'Answer only. B28 and B30 K/V and outputs; B34 x,g,u,z; terminal states through L40, native first word.')
    plan['acquisition']['capture']['readouts']=['answer']
    validate_plan(plan);return plan,q,s
def prior():
    need(file_sha(pred.D/'index.json')==REF and file_sha(pred.D/'locked.npz')==read(pred.D/'conclusion.json')['lock'],'forecast')
    for m in [paths,pred,sent]:b.prior(m)
def run(q,s):
    save(D/'questions.json',q)
    gpu.cuda(D,q,sent.D,paths.D)
def check(q,y):
    need(q==read(D/'questions.json') and np.isfinite(y).all(),'inputs')
    for l in range(29,41):
        a=np.load(D/f'base{l}.npy',mmap_mode='r')
        x=np.load(sent.D/f'main_hs{l:02d}.npy',mmap_mode='r')[:,-1]
        need(np.array_equal(a[:,0],x) and np.array_equal(a[:,1],x),'state '+str(l))
    for j in [0,1]:need(np.array_equal(y[:,j,:15],np.load(sent.D/'main_base.npz')['scores'][:,:15]),'base')
    out={}
    for l in [28,30,34]:
        data=np.load(D/f'block{l}.npz')
        if l in HEAD:
            t=np.load(sent.D/f'main_{l}.npz')['head'][:,:128]
            need(np.array_equal(data['heads'][:,0],t) and np.array_equal(data['heads'][:,I['whole']],t[gpu.alignment(q['cases'])]),'heads')
        for u in [k for k in data.files if k.endswith('dose')]:
            a=data[u].astype(float);v=np.sqrt((a*a).mean(0))
            out[str(l)+u[:-4]]=dict(rms=v.tolist(),ratio=(v/max(1e-15,v[0])).tolist(),zeros=(a==0).sum(0).tolist(),
                  passed=bool(v[0]>0 and (abs(v[1:]/v[0]-1)<.05).all()))
    z=data['z'];x=data['x'];old=np.load(sent.D/'main_address.npz')
    need(np.array_equal(old['x'],x[:,0]) and np.array_equal(z[:,0],old['z']),'B34 parity')
    for h in ['N','P','whole','bothN']:
        need(np.array_equal(z[:,I[h+'Z']],z[:,0]),'restored')
        for tag in (['G','U','Z','ZR'] if h in ['N','P'] else ['Z','ZR']):
            need(np.array_equal(x[:,I[h]],x[:,I[h+tag]]),'upstream')
        if h in ['N','P']:need(np.array_equal(z[:,I[h+'only']],z[:,I[h]]),'only')
    return out
def alignment(v,w,f):
    return prev.ratio((v*w).sum(1),(w*w).sum(1),f)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];N=len(rows);fam=np.array([u['family'] for u in rows])
    flower=np.array([u['field']=='flower' for u in rows]);latin=np.array([u['name']=='taxon' for u in rows])
    y=np.load(D/'scores.npy');doses=check(q,y)
    pick=b.color(y.reshape(-1,16),q).reshape(N,-1)
    data=np.load(D/'block34.npz');X=data['x'];g,u,z=[f64(data[k]) for k in ['gate','up','z']]
    score0=center(y);effect=score0-score0[:,:1]
    changed=pick!=pick[:,:1];mate=gpu.alignment(rows)
    gap=score0[mate,0]-score0[:,0];contrast=pick[:,0]!=pick[mate,0]
    known=read(sent.D/'natural.json');correct=np.array([v['strict'] is True for v in known if v['stage']=='main'])
    strict=correct&flower
    ident=np.stack([pred.identify(q,f64(X[:,j])) for j in range(len(ARMS))],1)
    if first:np.save(D/'identity.npy',ident)
    need(np.max(abs(ident-np.load(D/'identity.npy')))<1e-8,'identity')
    good=ident[:,:,1]>0;lock0=dict(np.load(pred.D/'locked.npz'))
    need(np.max(abs(lock0['identity']-ident[:,0]))<1e-9,'lock')
    rep=dict(doses=doses);stats=[]
    for group,m in dict(all=flower|~flower,flower=flower,fruit=~flower,latin=latin,common=~latin).items():
        part=rep[group]={};f=fam[m];d=gap[m]
        part['n']=int(m.sum());part['families']=len(set(f));part['known_flower']=int((m&strict).sum())
        for k,j in I.items():
            delta=effect[m,j];transfer=alignment(delta,d,f)
            group0=dict(group=group,arm=k,n=int(m.sum()),right=int(good[m,j].sum()),changed=int(changed[m,j].sum()),
              lost=int((changed[:,j]&m&strict).sum()),changed_color=int((changed[:,j]&m&lock0['eligible']).sum()),
              rms=float(np.sqrt((delta**2).sum(1).mean())),shift=transfer[0],lo=transfer[1],hi=transfer[2],
              dz=float(np.sqrt(np.mean((z[m,j]-z[m,0])**2))),opposite=int((m&contrast&(pick[:,j]==pick[mate,0])&(pick[mate,0]>=0)).sum()))
            stats.append(group0)
        for h in ['N','P','bothN','whole']:
            t=I[h];w=I[h+'Z'];c=I[h+'ZR']
            a=effect[m,t];rest=effect[m,w];roll=effect[m,c]
            diff=alignment(roll-rest,a,f)
            v=part[h]=dict(path=alignment(a-rest,a,f),roll=alignment(a-roll,a,f),gain=diff,
                 supported=bool(doses['34'+h]['passed'] and diff[0]>=.05 and diff[1]>0),
                 lost=int((m&changed[:,t]&strict).sum()),rescued=int((m&changed[:,t]&strict&~changed[:,w]).sum()),
                 induced=int((m&~changed[:,t]&strict&changed[:,w]).sum()),
                 roll_rescue=int((m&changed[:,t]&strict&~changed[:,c]).sum()))
            if h in ['N','P']:
                v['component']={k:alignment(a-effect[m,I[h+k]],a,f) for k in ['G','U']}
                v['only']=alignment(effect[m,I[h+'only']],a,f)
                controls={k:ci(good[m,I[h+k]].astype(float)-good[m,t],f) for k in ['near','roll']}
                v['identity']=controls
                v['id_pass']=bool(all(x[0]>=.05 and x[1]>0 for x in controls.values()) and all(doses[str(l)+h]['passed'] for l in HEAD))
        part['source']=alignment(effect[m,I['bothN']]-effect[m,I['bothP']],d,f)
        part['source_pass']=bool(part['source'][0]>=.05 and part['source'][1]>0)
    for h in ['N','P']:
        j=I[h];forecast=rep['predict'+h]={};est=lock0[h+'pred']
        forecast['score']=prev.test_forecast(effect[:,j],est[:,:11],np.zeros((N,11)),fam)
        forecast['unit']=prev.test_forecast((z[:,j]-z[:,0])[:,None],est[:,11:],lock0[h+'direct'][:,2:],fam)
        forecast['risk']=prev.risk(lock0['eligible'],changed[:,j],fam,dict(pred=lock0[h+'risk'],base=lock0['margin']))
        lost=good[:,0]&~good[:,j];new=ident[:,j,2]
        actual=lock0[h+'identity'][:,2]==new;simple=ident[:,0,2]==new
        gain=prev.ratio((actual.astype(float)-simple)*lost,lost,fam)
        forecast['wrong']=dict(events=int(lost.sum()),pred=int((actual&lost).sum()),base=int((simple&lost).sum()),gain=gain,
           passed=bool(lost.sum()>=20 and gain[0]>=.10 and gain[1]>0))
    tab=[dict(id=v['case_id'],taxon=v['taxon'],field=v['field'],name=v['noun'],strict_flower=bool(strict[i]),
           choices=pick[i].tolist(),right=good[i].tolist(),gate=g[i].tolist(),up=u[i].tolist(),z=z[i].tolist()) for i,v in enumerate(rows)]
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
