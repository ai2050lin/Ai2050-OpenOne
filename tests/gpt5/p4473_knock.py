"""Natural question only. Zero the same set of columns at every position, all aliases and controls."""
from contextlib import ExitStack
import p4473_keys as ky
from p4473_keys import (p,m,BASE,n,need,read,src,file_sha,digest,execute,make,validate_plan,c,r,HUES,LS,
  DIM,np,check_write,save,e,json,b,parent,HERE,bf,floats,threadpool_limits,lines,groups,interval,natural,identities)
ROOT=BASE/'knock';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='b4b850cc6996b4218f587e28aa43a2d9cdfc5fe1365869ec27f5c1d32a716107'
ARMS=['base','S64','neighbor','A64','Apeer','D64','Dpeer','N64','R64','S512','peer512','reset','roll']
N=len(ARMS)
RULE=('P4473 whole-column functional ablation. All 876; compare exact frozen name masks to a same-color peer '
 'on identical prompts. No role or target gate at intervention. At every position zero selected intermediate '
 'products, equivalent to down-column zeroing. Same indices for all prompts of source and controls, all '
 'other activity evolves. P4472 fixed N, random R, S512 side budget. S64 + restore natural B34 U9998 at '
 'prompt final, and independent arm adding one-coordinate rotation of each S64 path local down-output delta '
 'in residual stream. Validate RMS mismatch <=5% after rounding. Check native decision scores (15), last40, '
 'pre-reset last34, 9998 transfer. Score original strict first choice loss including ties and unrecognized. '
 'Margin = correct logsumexp minus max other color logsumexp, damage = base minus intervention. Compare '
 'own minus peer on same questions. Primary anchor and alternate order group >=20 dyads, effect >=.5 '
 'logit and >=10pp first damage excess in each, 95% paired lower >0 for both; mean loss above N64/R64/roll. '
 'Same-color peer damage <=.05 required for protection. Test same thresholds on disjoint aliases separately. '
 'Also report old vs new exposure, contrast A,D, role controls and fruit spill. Dyad bootstrap 4000 seed4473. '
 'Frozen S64 peer damage forecast on 202 held anchors per prior. No label input to selector. 3600s '
 'CUDA Qwen3-14B 14GiB, host 9GiB disk 4GiB, no weight writes.')
def design():
    q=ky.data();s=dict(arms=ARMS,keys=REF,seed=4440,forecasts=file_sha(ky.D/'forecasts.json'))
    return make(__file__,'knock','P4473 单题固定列在全位置消融，跨物名和部位测保护',
        '仅靠物名可选出跨表述、同色近邻可区分的功能单元。',
        '全位置固定名单清零，配对比较，恢复 9998，与等剂量错向做对照。',RULE,q,s,
        ['p4473_material.py','p4473_keys.py'],True,list(range(41)),
        'All positions, down_proj inputs B5/9/11. B34 U9998 restoration final prompt query only.')
def prior():
    need(file_sha(ky.D/'index.json')==REF,'key source')
    b.prior(ky);ky.prior()
def ids(rows,l):
    anchor,own,peer=identities(rows)
    a=np.load(ky.D/f'keys{l}.npz')
    ranks=np.load(r.D/f'rank{l}.npz')
    result={}
    for i,name in [(1,'S'),(3,'A'),(5,'D'),(9,'S')]:
        k=512 if i==9 else 64
        result[i]=a[name][own,:k]
        result[i+1]=a[name][peer,:k]
    for i,name in [(7,'N'),(8,'R')]:result[i]=np.tile(ranks[name][:64],(len(rows),1))
    result[11]=result[1]
    return result
def run(q,s):
    t,old,log=n.runner(D,3600,14)
    orig=q['cases'];size=len(orig);rows=orig+orig[:(-size)%8]
    pad=np.arange(len(rows))%size
    valid=t.from_numpy(ky.regions(rows)>0).cuda()
    def write(name,seq):np.save(D/(name+'.npy'),old.bits(t.cat(seq)[:size]))
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        xs=[old.inputs(net,rows[i:i+8]) for i in range(0,len(rows),8)]
        fields=[[x[0]] for x in xs];meta=[x[1:3] for x in xs];del xs
        for l in range(40):
            tape={}
            if l%4==0:check_write(D,2**30)
            if l in LS:
                ix={k:t.from_numpy(v[pad].astype(np.int64)).cuda() for k,v in ids(orig,l).items()}
                dose=[]
            with net.block(l) as layer:
                for j,(attention,rot) in enumerate(meta):
                    X=fields[j];cut=slice(8*j,8*j+8);keep=valid[cut]
                    if l==5:X=[X[0]]*N
                    memo={};track=[]
                    def early(mod,args):
                        v=args[0]
                        if k==1:memo['before']=t.nn.functional.linear(v,mod.weight,mod.bias).float()
                        if k in ix:
                            v.scatter_(2,ix[k][cut,None,:].expand(-1,v.shape[1],-1),0)
                            return (v,)
                    def after(_,args,y):
                        if k==1:memo['delta']=y.float()-memo.pop('before')
                        if k==12:
                            delta=memo.pop('delta').roll(1,-1)
                            v=(y.float()+delta).to(y.dtype)
                            def sq(d):return (d.square().sum(-1)*keep).sum(-1)
                            dose.append(t.stack([sq(delta),sq(v.float()-y.float()),sq(v.float()-y.float()-delta)],1))
                            return v
                    def unit(_,args):
                        x=args[0]
                        if k==11:x[:,-1,9998]=track[0]
                        track.append(x[:,-1,9998].clone())
                        return (x,)
                    with ExitStack() as hooks:
                        if l in LS:
                            hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(early))
                            hooks.enter_context(layer.mlp.down_proj.register_forward_hook(after))
                        if l==34:hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(unit))
                        for k,x in enumerate(X):X[k]=old.apply(layer,x,attention,rot)
                    fields[j]=X
                    if l==34:tape.setdefault('units',[]).append(t.stack(track,1))
                    if l in (5,9,11,27,33,39):
                        tape.setdefault('last'+str(l+1),[]).append(t.stack([x[:,-1] for x in X],1))
            if l in LS:
                del ix
                np.save(D/f'dose{l}.npy',t.cat(dose)[:size].cpu().numpy())
            for name,vals in tape.items():write(name,vals)
            log('B'+str(l),l+1,41)
        end=t.cat(tape['last40'])[:size];del fields
        out=[]
        for x in end.transpose(0,1):
            parts=[]
            for u in x.split(64):
                y=net.logits(t.nn.functional.pad(u,(0,0,0,64-len(u))))[:len(u)].float()
                vals,idx=y.topk(2,1)
                color=t.stack([t.logsumexp(y[:,j],1) for j in q['design']['choices']],1)
                parts.append(t.cat([color,idx,vals,t.logsumexp(y,1,keepdim=True)],1))
            out.append(t.cat(parts).cpu().numpy())
        np.save(D/'scores.npy',np.stack(out,1));log('done',41,41)
def margins(a,y):
    values=a[:,:,:len(HUES)].astype(float).copy()
    j=np.arange(len(y))
    truth=values[j,:,y].copy()
    values[j,:,y]=-np.inf
    return truth-values.max(axis=2)
def risk_report(rows,bad):
    forecast=read(ky.D/'forecasts.json');eligible=forecast['eligible']
    need(eligible==np.flatnonzero(groups(rows)['anchor']).tolist(),'eligibility')
    count=int(bad[eligible].sum())
    hits={k:int(bad[v['top']].sum()) for k,v in forecast['predictions'].items()}
    return dict(total=count,capacity=forecast['budget'],hits=hits,
          passed=count>=10 and 10*(hits['combined']-max(hits['gap'],hits['lexical']))>=count)
def analyze(rows,damage,delta,arms):
    grp=groups(rows);duo=np.array([x['duo'] for x in rows])
    stats=[];report={}
    for name,subset in grp.items():
        ids=duo[subset]
        info=report[name]=dict(n=len(ids),pairs=len(set(ids)))
        for i,k in enumerate(arms):
            v=info[k]=dict(group=name,arm=k,n=len(ids),pairs=len(set(ids)),damage=int(damage[subset,i].sum()),
                loss=float(delta[subset,i].mean()),excess=None,low=None,high=None,
                diff=None,diff_low=None,diff_high=None)
            comp={'S64':'neighbor','A64':'Apeer','D64':'Dpeer','S512':'peer512','reset':'S64'}
            if k in comp and comp[k] in arms:
                j=arms.index(comp[k])
                v['excess'],v['low'],v['high']=interval(damage[subset,i].astype(float)-damage[subset,j],ids)
                v['diff'],v['diff_low'],v['diff_high']=interval(delta[subset,i]-delta[subset,j],ids)
            stats.append(v)
    return report,stats
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];a=np.load(D/'scores.npy')
    need(np.isfinite(a).all() and np.array_equal(a[:,0,:15],natural(rows)[:,:15]),'native decision')
    for l in (6,10,12,28,34,40):
        x=np.load(D/f'last{l}.npy',mmap_mode='r')
        need(np.array_equal(x[:,0],natural(rows,l)[:,3]),'state')
        if l<=34:need(np.array_equal(x[:,1],x[:,11]),'pre-reset')
    z=n.f64(np.load(D/'units.npy'));need(np.array_equal(z[:,0],z[:,11]),'reset')
    dose={}
    for l in LS:
        power=np.load(D/f'dose{l}.npy').astype(float).sum(0)
        dose[str(l)]=[float(np.sqrt(x/power[0])) for x in power[1:]]
    need(max(abs(v[0]-1) for v in dose.values())<=.05,'dose')
    y=np.array([x['gold'] for x in rows])
    pred=b.color(a.reshape(-1,16),q).reshape(len(y),N)
    need(np.array_equal(pred[:,0],y),'native strict')
    margin=margins(a,y);delta=margin[:,:1]-margin;bad=pred!=y[:,None]
    report,stats=analyze(rows,bad,delta,ARMS)
    for k in ('anchor','order','clean'):
        u=report[k];v=u['S64']
        u['functional']=u['pairs']>=20 and v['diff']>=.50 and v['diff_low']>0 and v['excess']>=.10 and v['low']>0 and (
              v['loss']>max(u[ctrl]['loss'] for ctrl in ('N64','R64','roll')))
    report['specific']=report['anchor']['functional'] and report['order']['functional']
    report['safe']=report['anchor']['neighbor']['damage']<=.05*report['anchor']['n']
    report['risk']=risk_report(rows,bad[:,2])
    report['dose']=dose
    table=[dict(case_id=x['case_id'],refid=x['refid'],duo=x['duo'],role=x['role'],subset=x['subset'],gold=x['gold'],
             first=pred[i].tolist(),margin=margin[i].tolist(),units=z[i].tolist()) for i,x in enumerate(rows)]
    return report,table,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,4)
