"""Separate information in the incoming answer state from four late head outputs."""
from p4506_base import *
import p4506_terminal as tr
ROOT=BASE/'entry';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior06()
def design():
    return plan06(__file__,'entry','末位何时携带物种差异，四个注意力头分别传递多少',
        '若旧 42 题主要依赖末位已有的物种信号，较早切换末位来源应消除这批分歧。若两个原候选头主导读出，单独固定它们应比等投影量的邻头更接近四头联合固定。',
        '按供体索引，全部前文保持天然。指定层起用另一植物天然末位，在本题位置旋转下重算至答案。B23 固定四头全因子，逐头做等 O 范数邻头对照，交换同种异名和同属错配。复用 plain 自然、四头固定、两种跨名称和四头自由五个锚。',
        'Exposed Qwen3 only. Cuts at entries, not an additive partition. Exact control at B0; B23 free and all pin, alias and wrong native first15 and U9998 exact, tail32 <1e-4. '
        'Target residual before B23 = C23-natural. A cut preserves residual if R>.75 lower>.60, sign lower>.5. '
        'Strong single pin: against all minus free R>.5 signed lower>.5, gain >=.1 lower>0 vs O-matched neighbour and vs zero for last marginal. Require matched p99 relative norm error <=.05. '
        'Alias requires nearest of both peers in both directions on flower minus fruit in >=43/85, >=11/21 stable and pooled matched closer than mismatch by >=10% with positive family lower. '
        'Both frames 10/11 native and tail32 single and double. Head interactions descriptive. 4000 family draws seed4475. Lossless zero conflicts. CUDA2700s 72MiB.',
        dict(arms=tr.NAMES,entry=tr.START,source=tr.SOURCE,heads=[list(v) for v in tr.PINS]),['p4506_terminal.py'],True)
def run(q,s):save99(D,q,REF06);tr.trace(D,q)
def alias06(q,x,j,a,b):
    ok=jt.rowsets(q)
    def metric(z):
        y=one99(z,j).reshape(85,2,4,-1)
        return np.sum((y[:,0]-y[:,1])**2,-1)
    right=metric(x-a);wrong=metric(x-b);win=right<wrong;all4=win.all(1)
    gain=ratio((wrong-right).sum(1),wrong.sum(1),fam(q))
    return dict(matched=int(all4.sum()),stable=int(all4[ok].sum()),individual=int(win.sum()),gain=gain,
         passed=bool(all4.sum()>=43 and all4[ok].sum()>=11 and gain[0]>=.10 and gain[1]>0))
def matches(d,pairs):
    return en.match(d,[(pl.D,pairs)])
def outcome(q,d,names,base):
    group=sub06(q);tab=en.records(d,q);out={}
    for m in ['native','tail32']:
        x=np.load(d/'scores.npz')[m][:,:,:11]
        w=x.argmax(2);bad=w!=w[:,:1];err=bad[:,base]
        vals=out[m]={}
        for k,name in enumerate(names):
            y=bad[:,k]
            vals[name]=dict(bad=int(y.sum()),held=int((y&err).sum()),rescued=int((~y&err).sum()),
                new=int((y&~err).sum()),stableFlower=int((y&group['stableFlower']).sum()),equal=int((y&group['equal']).sum()),
                large=int((y&(margin(x[:,0])>.25)).sum()),tie=int((margin(x[:,k])==0).sum()))
    return out,tab
def cell(q,t,p,c):
    z=fit01(q,t,p,c);z['pass']=passed03(z);return z
def checks():
    need(np.array_equal(np.load(D/'sources.npy'),[tr.START,tr.SOURCE]),'sources')
    return matches(D,[(0,1),(14,7),(15,23),(16,15),(31,14)])
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rep=dict(anchor=checks(),norm={});out=[];data=np.load(D/'scores.npz')
    rep['top'],tab=outcome(q,D,tr.NAMES,16)
    scales=np.load(D/'scales.npz')
    for k in scales.files:
        a,b0,scale,r=scales[k].transpose(2,0,1).astype(float)
        need(np.isfinite(scale).all() and (b0>0).all(),'control')
        e=np.abs(r-a)/np.maximum(a,1e-12)
        rep['norm'][k]=dict(p99=np.quantile(e,.99,axis=0).tolist(),max=e.max(0).tolist(),maxScale=scale.max(0).tolist())
    for title,y in views05(data):
        for j,fr in enumerate(FRAMES):
            rep[title+'_'+fr+'_alias']=alias06(q,y[:,0],j,y[:,14],y[:,15])
            for tag in ['single','double']:
                key=title+'_'+fr+'_'+tag;r=rep[key]={}
                v=[segment(y[:,i],j,tag) for i in range(32)]
                t=v[16]-v[0];zero=np.zeros_like(t)
                for i in range(len(tr.CUTS)):
                    z=r[tr.NAMES[i]]=cell(q,t,v[i]-v[0],zero)
                    z['pass']=bool(z['R'][0]>.75 and z['R'][1]>.60 and z['signed'][1]>.50)
                a=v[16];b0=v[31];delta=b0-a
                for i,(l,h) in enumerate(tr.PINS):
                    k='B%dH%d'%(l,h);m=1<<i
                    z=r[k]=cell(q,delta,v[16+m]-a,v[10+i]-a)
                    z['last']=cell(q,delta,b0-v[31-m],zero)
                    z['pass']=bool(z['pass'] and z['last']['pass'] and rep['norm'][title.split('_')[0]+str(l)]['p99'][i%2]<=.05)
                base=v[16:32]
                r['additive']=cell(q,delta,sum(base[h]-a for h in [1,2,4,8]),zero)
                r['targets']=cell(q,delta,base[5]-a,base[10]-a)
                r['adjacent']=cell(q,delta,base[10]-a,base[5]-a)
                for k,z in r.items():
                    out.append(dict(target=key,arm=k,R=z['R'][0],lower=z['R'][1],gain=z['gain'][0],passed=z['pass']))
    if first:cpu_log(D)('complete',1,1)
    return rep,tab,out
if __name__=='__main__':launch06(ROOT,design,run,score,prior,True)
