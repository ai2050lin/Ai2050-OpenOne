"""P4476 evaluation. Intervene on matched *model inputs*, independent of reference answers."""
import p4476_forecast as fc,p4476_cuda as gpu
from p4476_forecast import (nat,p,BASE,mat,need,read,save,check_write,file_sha,digest,HUES,src,execute,logger,
    parent,validate_plan,HERE,lines,b,np,threadpool_limits,floats,Counter,make,ci,loss,center)
from p4476_cuda import ARMS
ROOT=BASE/'causal';D=ROOT/'local';PF=ROOT/'preflight.json'
RULE=('Model response only; no external fact intervention claims. Freeze P4476 forecasts and full 208 genus main panel '
 'before changes. Do not filter for correctness. 24 arms on saved hs28, terminal only from B28 to B39. '
 'Swap head A B28/H6, B B30/H5, H=AB, adjacent heads, K/V/KV changed tokens only, H plus restore B34/9998 '
 'product or one branch, transfer only H-induced z, Z swap z, Zg gate only, Zu up only, Zadj 9999. '
 'HR/ZR roll projected isolated changes by one. aliasH,aliasZ take post-O A and B or post-down Z direction '
 'from other name reversed order, scale to own individual projected norms, compare opposite direction, '
 'aliasHZ restore z. Measured doses group RMS within 5%, report zero controls, base and self bit-exact parity '
 '12 states and first 15 score fields required. Outcome centered eleven color logit vector. Primary different '
 'species panel: slope <native pair gap,move>/||gap||^2 aggregated, H >.05 over HR and aliasH minus '
 'oppositeH >.02, paired genus lower bounds >0. Compare Z vs rolled, g vs u, H-HZ separately, not additivity. '
 'H-HZ reduction >=.03 lower>0 for substantial pathway. U9998 effects compare projection to shared white '
 'direction and old fitted unit map. All shifts predicted from P4475 train only, R vs zero >.10, >=.05 gain '
 'vs scaled gap H with lower>0, alias R lower >0, both name-specific scores reported. Raw first flip '
 'prediction among valid unique first and same 11-way argmax: select riskiest quarter by pre-saved gap, '
 'claim only if >=20 changes and recall exceeds raw gap by >=.10. Any external scoring descriptive only. '
 'No weights changed. 4000 genus resamples seed4475. GPU12GiB host9GiB disk 6GiB 2700s.')
def design():
    q=fc.data()
    return make(__file__,'causal','P4476 未按正确性筛选的两头、9998 与跨别名定向干预',
        '旧干预可以预报新名称下的真实颜色分数变化，并且异名同向优于反向。','留整属两名两序，交换并恢复头和单元，错位和相反方向对照。',RULE,
        q,dict(forecast=file_sha(fc.D/'index.json'),parent=file_sha(nat.D/'index.json'),arms=ARMS,seed=4440),
        ['p4476_natural.py','p4476_forecast.py','p4476_cuda.py','p4474_rescue.py'],True,list(range(28,41)),
        'Natural and self exact, aligned terminal causal edges. First-step logits only.')
def prior():
    b.prior(fc);b.prior(nat)
    need(read(nat.D/'conclusion.json')['main']['passed'],'format')
def run(q,s):
    save(D/'questions.json',q)
    gpu.cuda(D,q,nat.D)
def parity(q,raw):
    need(q==read(D/'questions.json') and np.isfinite(raw).all(),'frozen')
    for l in range(29,41):
        orig=np.load(nat.D/f'main_hs{l:02d}.npy',mmap_mode='r')[:,3]
        states=np.load(D/f'last{l}.npy',mmap_mode='r')
        for j in [0,1]:need(np.array_equal(states[:,j],orig),'parity '+str(l))
    for j in [0,1]:
        need(np.array_equal(raw[:,j,:15],np.load(nat.D/'main_base.npz')['scores'][:,:15]),'decision')
    for tag,l in zip('AB',[28,30]):
        heads=np.load(D/f'block{l}.npz')['heads']
        need(np.array_equal(heads[:,0],np.load(nat.D/f'main_{l}.npz')['head'][:,:128]),'heads')
    z=np.load(D/'block34.npz')['z']
    need(np.array_equal(z[:,0],np.load(nat.D/'main_B34.npz')['product'][:,9998]),'product')
    for arm in ['HZ','aliasHZ']:need(np.array_equal(z[:,0],z[:,ARMS.index(arm)]),'restore')
def fit_stat(target,move):
    rng=np.random.default_rng(4475)
    def energy(v):return v.reshape(len(v),-1).sum(-1)
    num=energy(target*move);den=energy(target**2)
    ix=rng.integers(len(target),size=(4000,len(target)))
    z=num[ix].sum(1)/np.maximum(den[ix].sum(1),1.e-12)
    return [float(num.sum()/max(den.sum(),1.e-12)),*np.quantile(z,[.025,.975]).tolist()]
def ranked(raw,pred,mask):
    x=raw[:,0,:11];ok=(pred[:,0]>=0)&(x.argmax(1)==pred[:,0])&mask
    ids=np.where(ok)[0];size=len(ids)//4
    changes=(pred[:,ARMS.index('H')]!=pred[:,0]);n=int(changes[ok].sum())
    danger=dict(np.load(fc.D/'danger.npz'))
    hits={k:int(changes[ids[np.argsort(v[ids],kind='stable')[:size]]].sum()) for k,v in danger.items()}
    return dict(eligible=len(ids),slots=size,changed=n,hits=hits,passed=bool(n>=20 and hits['heads']-hits['base']>=.1*n))
def scores(q,raw):
    rows=q['cases'];n=len(rows);i=np.arange(n);mate=i^1
    z=center(raw);pred=b.color(raw.reshape(-1,16),q).reshape(n,-1)
    gap=z[mate,0]-z[:,0]
    moves={tag:z[:,j]-z[:,0] for j,tag in enumerate(ARMS)}
    moves['cut']=moves['H']-moves['HZ']
    doses={k:np.load(D/f'block{l}.npz')[k+'dose'].astype(float) for k,l in zip('ABZ',[28,30,34])}
    before=dict(np.load(fc.D/'before.npz'))
    est={k:np.repeat(x,2,axis=0)*np.where(i[:,None]%2, -1.,1.) for k,x in before.items()}
    tab=[];stats=[];report=dict(n=n,arms=len(ARMS),risk=ranked(raw,pred,np.ones(n,bool)))
    mask=fc.masks(rows);white=np.array([9 in (x['gold'],y['gold']) for x,y in zip(rows[::8],rows[1::8])])
    mask['white']=mask['diff']&white;mask['other']=mask['diff']&~white
    obs=[t for t in lines(nat.D) if t['stage']=='main']
    strict=np.array([v['strict'] for v in obs])
    idx=ARMS.index
    for key,g in mask.items():
        if not g.any():continue
        m=np.repeat(g,8)
        def pick(u):return u.reshape(-1,8,11)[g]
        t=pick(gap);r=report[key]=dict(genera=int(g.sum()),n=int(m.sum()),risk=ranked(raw,pred,m))
        r['dose']={}
        for k,ds in doses.items():
            v=ds[m];rms=np.sqrt((v**2).mean(0));e=rms[1:]/max(rms[0],1e-12)
            r['dose'][k]=dict(rms=rms.tolist(),ok=bool(np.max(abs(e-1))<=.05),zeros=(v==0).sum(0).tolist())
        for tag,move in moves.items():
            y=pick(move)
            v=fit_stat(t,y)
            # squared cosine energy on white-versus-mean-of-others direction
            share=float(np.sum(y[:,:,9]**2)*(11/10)/max(np.sum(y**2),1e-12))
            info=dict(panel=key,arm=tag,n=r['n'],slope=v[0],low=v[1],high=v[2],white=share,rms=float(np.sqrt((y**2).sum(2).mean())))
            if tag in ARMS:
                a=pred[:,idx(tag)];u=pred[:,0];eligible=(u>=0)&(u!=u[mate])&(u[mate]>=0)
                info.update(changed=int(sum((a!=u)&m)),valid_pair=int(sum(eligible&m)),to_mate=int(sum((a==u[mate])&m&eligible)),
                            strict=int(sum(strict&m)),lost=int(sum(strict&m&(a!=u))))
            stats.append(info);r[tag]=info
        for x,y in [('H','HR'),('H','Hadj'),('Z','ZR'),('Z','Zg'),('Z','Zu'),('H','HZ'),
                    ('aliasH','oppositeH'),('aliasZ','oppositeZ'),('V','K'),('aliasH','aliasHZ')]:
            r[x+'-'+y]=fit_stat(t,pick(moves[x]-moves[y]))
        r['forecast']={}
        for arm in ['H','HZ','cut','Z']:
            actual=pick(moves[arm]);u=pick(est[arm]);ctrl=pick(est['simple']) if arm=='H' else None
            r['forecast'][arm]=dict(own=loss(actual,u,ctrl),alias=loss(actual,u[:,np.arange(8)^6]),
                latin=loss(actual[:,:4],u[:,:4]),common=loss(actual[:,4:],u[:,4:]),
                alias_direction=loss(actual,actual[:,np.arange(8)^6]))
            if arm=='H':
                r['forecast'][arm]['simple']=loss(actual,ctrl)
                r['forecast'][arm]['with_z_restored']=loss(actual,pick(est['HZ']))
        v=r['forecast']['H']['own'];u=r['H-HR'];w=r['aliasH-oppositeH']
        r['passes']=dict(forecast=bool(v['R'][0]>.10 and v['gain'][0]>=.05 and v['gain'][1]>0),
            heads=bool(u[0]>.05 and u[1]>0 and all(r['dose'][x]['ok'] for x in 'AB')),
            alias=bool(w[0]>.02 and w[1]>0 and all(r['dose'][x]['ok'] for x in 'AB')),
            path=bool(r['cut']['slope']>=.03 and r['cut']['low']>0))
    for j,v in enumerate(rows):
        tab.append(dict(case_id=v['case_id'],panel=v['panel'],field=v['field'],type=v['name'],noun=v['noun'],order=v['order'],
             gold=v['gold'],first=pred[j].tolist(),H_norm=float(np.linalg.norm(moves['H'][j])),Z_norm=float(np.linalg.norm(moves['Z'][j])),
             H_error=float(np.linalg.norm(moves['H'][j]-est['H'][j])),Z_error=float(np.linalg.norm(moves['Z'][j]-est['Z'][j]))))
    return report,tab,stats
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw=np.load(D/'scores.npy')
    parity(q,raw)
    return scores(q,raw)
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,6)
