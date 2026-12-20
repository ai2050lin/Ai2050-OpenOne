"""Trace tilted RMS coordinates for 60 natural updates. Freeze natural attention throughout."""
from p4501_base import *
import p4501_field as field
ROOT=BASE/'source';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='f9f7c5d10ba926f98321041790d7644cd1aed30a124103d708231802c56973c1'
def prior():prior01();checkmod(field,PAR)
def design():
    return plan01(__file__,'source','逐层分解末端值的前馈、注意力和归一化增量，核对自然写入和花果双差',
    'B12 前至 B23 前物种差改善主要来自 MLP 的向量新增，且在完整真实注意力与非白十色双差上也保持优势。',
    '固定每步的实际分母计算路径并对分子和缩放取对称差，另重算固定末端分母的五段历史投影。用冻结的名称注意力和开发参考算传入，再以原本的 J 估算颜色。',
    'Exposed, no early forecast. For each endpoint through its own depth, separate changes in scalar '
    'RMS gain and raw projected numerator by midpoint identity, compare endpoint gain ledger. '
    'Require exact telescoping, sum replay relative <.01 for V, old 5 bands per head relative <.0001. '
    'Main comparison start hs12 plus only cumulative MLP numerator through B22 vs attention numerator '
    'and both RMS terms, R>.1 gain>=.05 lower>0 over each and start on species V and D, F doubles '
    'in both frames. Also omission from hs23. Per-layer signed shares descriptive only. Prior dev '
    'alignment, true terminal weights and J. Family 4000 seed4475 CPU900s 72MiB.',
    dict(field=PAR,pre=12,post=23),['p4501_field.py'])
def run(q,s):save99(D,q,PAR)
def norm(y):return np.linalg.norm(y)
def head(q,l,log):
    z=np.load(span89.D/f'b{l}.npz');g=f64(z['gamma']);W=f64(z['V'])*g[None,:]
    eps=float(z['epsilon']);true=f64(z['raw']);g0=z['norm'].astype(float)
    M=rank89.operator(q,packet(l,q))
    n=geom01(q)[-1][DEV//2:]
    def value(x):return pool98(x[1048:],n)
    def readD(x):return M(x)[DEV:]
    def channels(x):
        return value(x),readD(x)
    def feat(i):
        a=f64(field.state(i))
        return a@W.T,(np.mean(a*a,axis=1,keepdims=True)+eps)**-.5
    def sub(a):return ag.pairdiff(value(a))
    ref=sub(true)
    start,a=feat(0)
    final=readD(true)
    inputs={'truth':channels(true),'embedding':channels(start*a)}
    total=start*a;events=[];history=np.zeros_like(z['pieces'],dtype=float)
    history[0]=g0*start
    pieces={k:np.zeros_like(start) for k in ['att','mlp','rA','rM','attFixed','mlpFixed']}
    for j in range(2*l):
        b0,r=feat(j+1)
        step=j//2;typ='att' if j%2==0 else 'mlp';tag='rA' if j%2==0 else 'rM'
        add=.5*(r+a)*(b0-start);gain=.5*(b0+start)*(r-a);fix=g0*(b0-start)
        total+=add+gain
        u=next(i for i,(lo,hi) in enumerate(span89.BANDS) if lo<=step<hi)
        history[2*u+1+j%2]+=fix
        if 12<=step<23:
            pieces[typ]+=add;pieces[tag]+=gain;pieces[typ+'Fixed']+=fix
        if (j+1) in [16,24,38,46,2*l]:
            inputs['hs'+str((j+1)//2)]=channels(b0*r)
            if j+1==24:inputs['startFixed']=channels(b0*g0)
        def power(x,y):return float((x*y).sum()/(y*y).sum())
        for k,x in [('write',add),('gain',gain),('fixed',fix),('path',b0*r)]:
            s0=sub(x);d0=readD(x)
            for f,fr in enumerate(FRAMES):
                v=ref[f];d=dbl(one99(final,f))
                events.append(dict(case=str(l)+'_'+fr+'_'+str(j)+'_'+k,head=l,frame=fr,block=step,op=typ,term=k,
                   species=power(s0[f],v),double=power(dbl(one99(d0,f)),d),
                   R=float(1-(norm(v-s0[f])/norm(v))**2)))
        start,a=b0,r
        if j%10==9:log('head'+str(l)+'_'+typ,(0 if l==28 else 56)+j+1,116)
    old=z['pieces'].astype(float)
    replay=float(norm(total-true)/norm(true));exact=float(norm(total-start*a)/norm(true))
    band=float(norm(history-old)/norm(old))
    need(exact<1e-9 and replay<.01 and band<1e-4,'old RMS '+str((exact,replay,band)))
    v,d=inputs.pop('hs'+str(l));inputs['end']=(v,d)
    for k in ['att','mlp','rA','rM','attFixed','mlpFixed','rms','attTotal','mlpTotal','both']:
        x=pieces.get(k)
        if x is None:x={'rms':pieces['rA']+pieces['rM'],'attTotal':pieces['att']+pieces['rA'],
           'mlpTotal':pieces['mlp']+pieces['rM'],'both':pieces['att']+pieces['mlp']}[k]
        y=channels(x)
        inputs[k]=tuple(a+b for a,b in zip(inputs['startFixed' if 'Fixed' in k else 'hs12'],y))
        if 'Fixed' not in k:inputs['omit_'+k]=tuple(a-b for a,b in zip(inputs['hs23'],y))
    for i in range(2):
        need(np.allclose(inputs['both'][i]+inputs['rms'][i]-inputs['hs12'][i],inputs['hs23'][i],atol=1e-8),'split')
    return inputs,events,dict(Vrelative=replay,exact=exact,band=band)
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    J=j10(np.load(rev94.D/'full.npy')[DEV:].astype(float))
    y=real01('native','v')
    tab=[];out=[];z={'errors':{}};both=[]
    for l in HEAD:
        a,records,e=head(q,l,log)
        both.append(a);tab.extend(records);z['errors'][str(l)]=e
    V={k:np.hstack([a[k][0] for a in both]) for k in both[0]}
    D0={k:np.hstack([a[k][1] for a in both]) for k in both[0]}
    need(np.allclose(D0['truth'],early.observations(q)[4],atol=1e-6),'aligned')
    P={k:act(J,d) for k,d in D0.items()}
    for i,fr in enumerate(FRAMES):
        for target,p,t in [('V',{k:ag.pairdiff(x)[i] for k,x in V.items()},None),
                           ('D',{k:early.minus_species(one99(x,i)) for k,x in D0.items()},None),
                           ('Ddouble',{k:dbl(one99(x,i)) for k,x in D0.items()},None),
                           ('F',{k:dbl(one99(x,i)) for k,x in P.items()},dbl(one99(y,i)))]:
            if t is None:t=p['truth']
            tag=target+'_'+fr;r=z[tag]={}
            for k,v in p.items():
                b0=r[k]=stats99(q,t,v,p['hs12'])
                if k=='mlp':
                    b0['controls']={u:stats99(q,t,v,p[u])['gain'] for u in ['att','rms']}
                    b0['all']=bool(b0['passed'] and all(w[0]>=.05 and w[1]>0 for w in b0['controls'].values()))
                out.append(dict(target=tag,method=k,R=b0['R'][0],low=b0['R'][1],high=b0['R'][2],gain=b0['gain'][0]))
    log('score',116,116)
    return z,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
