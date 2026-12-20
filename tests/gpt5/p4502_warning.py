"""Local differential forecast of a disagreement with the old individual intervention."""
from p4502_base import *
ROOT=BASE/'warning';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior02()
def design():
    return plan02(__file__,'warning','固定原干预分数，预测让花果共用输入后哪些首位会变化',
      '在原本就接近并列的题之外，真实施加的方向和题目特定的末段导数仍能预报风险。B34 MLP 或末位自读导数省略会造成损失。',
      '沿用 P4501 own 和 res23，不以平均后分数做输入。比较名义与真实剂量、导数、改部位导数、按首二差等量预警。保留全部误报漏报。',
      'Exposed. Use score of unpooled anchor and natural J to predict new score after shared subtraction. '
      'Primary desired dose, actual BF16 rounded dose separate. Risk is 11-way winner change. Need >=20 positives, '
      'both precision/recall >=.70, F1 gain .05 lower>0 over equal-count smallest margin and part-swapped J '
      'both frames. Full vs no34/noS for actuator differences, and total pooled response: require R>.10 gain '
      '>=.05 lower>0 on single and double both frames, both precisions. No fresh labels or edit. '
      'Bootstrap by family 4000 seed4475, CPU900s 72MiB.',dict(anchors=['own','res23']))
def run(q,s):save99(D,q,REF02)
def stats0(y,p):
    h=(p&y).sum();n=p.sum();t=y.sum()
    return dict(n=int(t),flagged=int(n),hit=int(h),false=int(n-h),miss=int(t-h),
                precision=float(h/max(n,1)),recall=float(h/max(1,t)),F1=float(2*h/max(t+n,1)))
def gain0(y,p,c,f):
    # Multinomial frequency of resampled families. Undefined replicates omitted explicitly.
    _,a=np.unique(f,return_inverse=True);n=int(a.max()+1)
    draws=np.random.default_rng(4475).integers(0,n,(4000,n))
    def count(v):
        return np.bincount(a,weights=flat(v).sum(1),minlength=n)[draws].sum(1)
    def f1(x):
        top=count(x&y)*2;b0=count(x)+count(y)
        return np.divide(top,b0,out=np.full(len(top),np.nan),where=b0>0)
    vals=f1(p)-f1(c)
    if not np.isfinite(vals).any():return [0.,0.,0.,0]
    return [stats0(y,p)['F1']-stats0(y,c)['F1'],*map(float,np.nanpercentile(vals,[2.5,97.5])),int(np.isfinite(vals).sum())]
def readJ():
    return {k:np.load(rev94.D/(k+'.npy'))[DEV:].astype(float) for k in ['full','no34','noS']}
def estimates(q):
    a=readJ();a.update(part=sp02(a['full']),congener=a['full'][np.arange(N)^2])
    return a
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    z=estimates(q)
    out=[];tab=[];rep={'positions':origins(q)}
    for i,mode in enumerate(['native','tail32']):
        raw=raw02(mode)
        for old,new in [('own','truePart'),('res23','predPart')]:
            base=raw[:,0];x=raw[:,mix.idx(old)];u=raw[:,mix.idx(new)]
            y=x.argmax(1)!=u.argmax(1)
            if old=='own' and mode=='native':
                cases={a['case'].split('truePart_',1)[1] for a in lines(risk1.D) if a['case'].startswith('native_own_truePart_')}
                need(len(cases)==42 and cases=={r['case_id'] for r,f in zip(testrows(q),y) if f},'identity')
            def gap(v):
                w=np.sort(v,axis=-1);return w[:,-1]-w[:,-2]
            m=gap(x);preds={};deltas={}
            for dose,fn in [('desired',delta02),('applied',realized)]:
                dx=fn(old)-fn(new)
                for k,J in z.items():
                    key=dose+'_'+k
                    deltas[key]=act(J,dx)
                    preds[key]=(x+deltas[key]).argmax(1)
            for j,fr in enumerate(FRAMES):
                sl=slice(680*j,680*j+680);g=y[sl]
                hits={k:v[sl]!=x[sl].argmax(1) for k,v in preds.items()}
                h=hits['desired_full']
                hits['margin']=np.argsort(np.argsort(m[sl],kind='stable'),kind='stable')<h.sum()
                block=mode+'_'+old+'_'+fr
                a=rep[block]={'hits':{k:stats0(g,v) for k,v in hits.items()}}
                gain=a['gain']={k:gain0(g,h,hits[k],fam(q)) for k in ['margin','desired_part']}
                v=a['hits']['desired_full']
                a['passed']=bool(v['n']>=20 and min(v['precision'],v['recall'])>=.70 and all(t[0]>=.05 and t[1]>0 for t in gain.values()))
                a['medianGap']={k:float(np.median(m[sl][p])) if p.any() else None for k,p in [('positive',g),('rest',~g)]}
                out.append(dict(target=block,passed=a['passed'],**v,margin=a['hits']['margin']['hit']))
                for name,t,terms in [('change',center(u-x),deltas),('pooled',center(base-u),{k:act(w,delta02(new)) for k,w in z.items()})]:
                    for tag in ['single','double']:
                        target=segment(t,j,tag);vals={k:segment(p,j,tag) for k,p in terms.items()}
                        w=vals['desired_full' if name=='change' else 'full']
                        a[name+'_'+tag]={k:stats99(q,target,w,p) for k,p in vals.items()}
            for j,r in enumerate(testrows(q)):
                tab.append(dict(case=mode+'_'+old+'_'+r['case_id'],noun=r['noun'],margin=float(m[j]),after=float(gap(u[j:j+1])[0]),
                      anchor=int(x[j].argmax()),observed=int(u[j].argmax()),flip=bool(y[j]),**{k:int(v[j]) for k,v in preds.items()}))
        log(mode,i+1,2)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
