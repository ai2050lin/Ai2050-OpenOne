"""Decisions and signed effects for pre-specified native components."""
import p4475_forecast as fc,p4475_cuda as gpu
from p4475_forecast import (nat,p,BASE,h,oldn,mat,k,late,n,need,read,save,src,execute,file_sha,digest,validate_plan,lines,np,
     floats,natural,check_write,HERE,HUES,b,parent,logger,threadpool_limits,make,ci,Counter,Tokenizer)
from p4475_cuda import ARMS
ROOT=BASE/'causal';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='0b3ee6bffb50ae408a034b6c2194b5ffbc46869fe4ecbe2bffd597fc67c715a0'
RULE=('Intervention on P4475 main first+closed correct in both species per order. All valid pairs without '
 're-selecting responses. New split means families outside P4474 40 dyads. Older 876 same name flower vs fruit '
 'and combined fruitseed only when exact token alignment and different correct answer; diagnostic only. '
 'A=B28H6 B=B30H5 C=B30U5711 D=B31U2063. Exchange only natural terminal pre-O vector or pre-down '
 'product across paired names/parts. H=AB, M=CD, HM=all, self, adjacent, projected residual delta rolled by '
 'one as equal-dose control (within 5% RMS), Hquarter adds quarter natural difference, HresetM restore C,D. '
 'Z suffix restores B34 U9998 after intervention, onlyHZ moves H-induced U9998 alone, Z swaps it, Hgate and Hup '
 'restore corresponding branch. AV/BV/V, K, KV swap changed-token projections for those two terminal heads only, '
 'preV all prefix value on these heads. Exact parity base/self. Main effect slope on donor vs original hue gap, '
 'relative to its change in natural mate. H must exceed .10, A and B .03 individually, M .03 joint, '
 'paired genus lower>0 vs dose control in both NP and PN, >=20 genera each outside panel, >=8 same controls. '
 'Restoring U9998 should cut H slope by >=.03 lower>0 both, separately report white-involved and others. '
 'Require damage rate <=5% on same color conditional. Observed counts of 12 and 6 novel genera permit descriptive stress test only. No claim of edit or mechanism for cases with incompatible '
 'controls. Scores first step, natural donor alignment not goal-directed writing. No mixed part pooling. '
 'Primary screening only, genus 4000 bootstrap seed4475. GPU12GiB host 9GiB disk4GiB 2700s.')
def select():
    q=fc.data();rows=q['cases']
    hits=[x['strict'] for x in lines(nat.D) if x['stage']=='main']
    fresh=[i for i in range(len(rows)) if hits[i] and hits[i^1]]
    selected=[dict(rows[i],group=rows[i]['panel'],srcidx=i) for i in fresh]
    other=k.data()['cases'];owners=k.identities(other)[1];past=[]
    skipped=[]
    for i,v in enumerate(other):
        if v['role'] not in ('fruit','fruitseed'):continue
        j=int(owners[i]);u=other[j]
        if v['gold']==u['gold'] or v['spans']!=u['spans'] or len(v['ids'])!=len(u['ids']):
            skipped.append(i);continue
        changes=[a for a,(x,y) in enumerate(zip(u['ids'],v['ids'])) if x!=y]
        if not changes or not set(changes)<=set(v['spans']['P']):skipped.append(i);continue
        need(u['noun']==v['noun'] and u['order']==v['order'],'part')
        for t in [j,i]:
            selected.append(dict(other[t],group=v['role'],pair=10000+i,srcidx=t,changed=changes,unseen=False))
            past.append(t)
    return dict(q,cases=selected),dict(fresh=fresh,past=past,skipped=skipped,arms=ARMS,seed=4440,forecast=REF)
def design():
    q,s=select()
    return make(__file__,'causal','P4475 同属物种首选与花果对照的四连接干预及 9998 路径',
      '两头转移能改变同属植物花色的特定分差，部分作用经过 9998。','只换问题末位候选读写，配对等剂量方向与恢复。',RULE,
      q,s,['p4475_natural.py','p4475_forecast.py','p4475_cuda.py'],True,list(range(12,41)),
      'Terminal attention and MLP interventions, readout first-step logit and B34 gate, up, z.')
def prior():
    need(file_sha(fc.D/'index.json')==REF,'forecast')
    b.prior(fc);fc.prior()
def run(q,s):
    save(D/'questions.json',q)
    gpu.execute_cuda(D,q,s['past'],s['fresh'],nat.D)
def parity(q,s,raw):
    size=len(s['fresh']);past=q['cases'][size:]
    need(read(D/'questions.json')==q and np.isfinite(raw).all(),'data')
    for l in range(28,41):
        if l==28:continue
        u=np.load(nat.D/f'main_hs{l:02d}.npy',mmap_mode='r')[s['fresh'],3]
        if past:u=np.concatenate([u,natural(past,l)[:,3]])
        v=np.load(D/f'last{l}.npy',mmap_mode='r')
        for ix in [0,ARMS.index('self')]:need(np.array_equal(v[:,ix],u),'hs'+str(l))
    original=np.load(nat.D/'main_base.npz')['scores'][s['fresh']]
    if past:original=np.concatenate([original,natural(past)])
    for j in [0,ARMS.index('self')]:need(np.array_equal(raw[:,j,:15],original[:,:15]),'logits')
    for l in [28,30,31,34]:
        x=np.load(D/f'block{l}.npz');y=np.load(nat.D/(f'main_{l}.npz' if l!=34 else 'main_B34.npz'))
        if l in (28,30):
            need(np.array_equal(x['heads'][:size,0],y['head'][s['fresh'],:128]),'head')
        if l in (30,31):
            for name in ['gate','up','z']:need(np.array_equal(x[name][:size,0],y[name][s['fresh'],0]),'unit')
        if l==34:need(np.array_equal(x['z'][:size,0],y['product'][s['fresh'],9998]),'9998')
def slope(y,t,g):
    labels=np.unique(g,return_inverse=True)[1]
    num=np.bincount(labels,weights=y*t);den=np.bincount(labels,weights=t*t)
    a=np.random.default_rng(4475).integers(len(num),size=(4000,len(num)))
    vals=num[a].sum(1)/np.maximum(den[a].sum(1),1e-12)
    return [float(num.sum()/max(1e-12,den.sum())),*np.quantile(vals,[.025,.975]).tolist()]
def risks(rows,bad):
    d=read(fc.D/'risk.json')
    loc={x['srcidx']:i for i,x in enumerate(rows) if x['group']=='same'}
    need(sorted(loc)==d['eligible'],'risk population')
    n=int(bad[list(loc.values())].sum()) if loc else 0
    hits={name:sum(int(bad[loc[i]]) for i in d[name]) for name in ['head','baseline']}
    return dict(n=len(loc),loss=n,hits=hits,slots=len(d['head']),
                passes=n>=10 and 10*(hits['head']-hits['baseline'])>=n)
def groups(rows):
    def col(key):return np.array([v[key] for v in rows])
    diff=col('group')=='diff';new=diff&col('unseen');white=col('gold')==9
    inc=white|white[np.arange(len(rows))^1]
    base=dict(diff=diff,new=new,seen=diff&~new,same=col('group')=='same',fruit=col('group')=='fruit',
              fruitseed=col('group')=='fruitseed',newWhite=new&inc,newOther=new&~inc,
              otherWhite=diff&inc,otherNoWhite=diff&~inc)
    for v in ('diff','new','same','seen','newWhite','newOther'):
        for order in ['NP','PN']:base[v+order]=base[v]&(col('order')==order)
    return {a:v for a,v in base.items() if v.any()}
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];size=len(rows);ix=np.arange(size);flip=ix^1
    raw=np.load(D/'scores.npy');parity(q,s,raw)
    y=np.array([v['gold'] for v in rows])
    g=np.array([v['genus'] for v in rows]);pair=np.array([v['pair'] for v in rows])
    pred=b.color(raw.reshape(-1,16),q).reshape(size,-1)
    need((pred[:,0]==y).all(),'strict')
    same=y==y[flip];x=raw[:,:,:11].astype(float)
    margin=x[ix,:,y[flip]]-x[ix,:,y]
    ref=-margin[flip,0]-margin[:,0]
    changes=margin-margin[:,:1]
    wrong=pred!=y[:,None]
    moved=(pred==y[flip,None])&(~same[:,None])
    dos={name:np.load(D/f'block{l}.npz')[name+'dose'].astype(float) for name,l in zip('ABCD',[28,30,30,31])}
    z=floats(np.load(D/'block34.npz')['z']).astype(float)
    tabs=[];stats=[];rep={'risk':risks(rows,wrong[:,ARMS.index('H')])}
    for i,r in enumerate(rows):
        tabs.append(dict(case_id=r['case_id'],noun=r['noun'],order=r['order'],index=r['srcidx'],pair=r['pair'],
            group=r['group'],gold=int(y[i]),donor=int(y[flip[i]]),ref=float(ref[i]),first=pred[i].tolist(),
            change=changes[i].tolist(),z=z[i].tolist()))
    for group,mask in groups(rows).items():
        rr=ref[mask];gg=g[mask]
        is_same=bool(same[mask].all())
        dose={};ok={}
        for tag,a in dos.items():
            rms=np.sqrt((a[mask]**2).mean(0))
            ratio=rms[1:]/np.maximum(rms[0],1e-10)
            dose[tag]=dict(rms=rms.tolist(),ratio=ratio.tolist());ok[tag]=bool(np.max(abs(ratio-1))<=.05)
        out=rep[group]=dict(n=int(len(gg)),genera=int(len(set(gg))),pairs=int(len(set(pair[mask]))),dose=dose)
        for j,arm in enumerate(ARMS):
            v=changes[mask,j];effect=slope(v,rr,gg) if not is_same else [None]*3
            dist=np.linalg.norm((x[mask,j]-x[mask,0])-np.mean(x[mask,j]-x[mask,0],axis=1)[:,None],axis=1)
            info=dict(group=group,arm=arm,n=len(gg),genera=out['genera'],pairs=out['pairs'],
                slope=effect[0],low=effect[1],high=effect[2],loss=int(wrong[mask,j].sum()),invalid=int((pred[mask,j]<0).sum()),
                to_mate=int(moved[mask,j].sum()),both=int((moved[mask,j]&moved[flip[mask],j]).sum()//2),
                hue_rms=float(np.sqrt(np.mean(dist**2))),z_rms=float(np.sqrt(np.mean((z[mask,j]-z[mask,0])**2))))
            out[arm]=info;stats.append(info)
        if is_same:continue
        for a,c0 in [('A','AR'),('B','BR'),('C','CR'),('D','DR'),('H','HR'),('M','MR'),('H','HZ'),('H','HresetM'),
                     ('H','Hadj'),('HM','HMZ'),('M','MZ'),('V','K'),('B','A')]:
            out[a+'-'+c0]=slope(changes[mask,ARMS.index(a)]-changes[mask,ARMS.index(c0)],rr,gg)
        out['dose_ok']=ok
    for a0 in ['H','A','B','M','HZ']:
        def passes(order):
            out=rep.get('new'+order,{})
            if out.get('genera',0)<20 or rep.get('same'+order,{}).get('genera',0)<8:return False
            if a0=='HZ':return out['H-HZ'][0]>=.03 and out['H-HZ'][1]>0
            return (out[a0]['slope']>=(.1 if a0=='H' else .03) and out[a0+'-'+a0+'R'][1]>0 and
                 all(out['dose_ok'][i] for i in {'H':'AB','M':'CD'}.get(a0,a0)))
        rep['pass_'+a0]=all(passes(v) for v in ['NP','PN'])
    rep['protection']=all(v in rep and rep[v]['genera']>=8 and rep[v]['H']['loss']<=.05*rep[v]['n'] for v in ['sameNP','samePN'])
    return rep,tabs,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,4)
