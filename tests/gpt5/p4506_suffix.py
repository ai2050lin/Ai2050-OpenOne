"""Do the two part-sensitive B25 V groups also carry species differences?"""
from p4506_base import *
import p4506_value as val,p4506_entry as entry
ROOT=BASE/'suffix';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior06()
def design():
    return plan06(__file__,'suffix','原题后文 V 的物种差异是否集中在部位词、G3 与 G6',
        '若在部位对照中有效的 V 组也承担同部位物种差异，则 G3 和 G6 联合应稳定超过两个对照组。若部位词已足够，单换该位置应复现完整后文值的效果。',
        '不翻花果，不加部位提示。N 作为起点，后文 K 不变，单换 V 组和反向留一，部位词与其余位置、早中晚三段互补。按 N 臂当前查询计算 V 经 O 各列的局部写入强度，不把列强度当干预。',
        'Exposed. Target NV-N. Native first15 and U9998 exact vs plain, tail32 max abs <1e-4 for natural/N/NV/C. '
        'G36 vs G25 overall, part vs rest, bands vs complement, G6 vs G7 and G3 vs G7. NownE also exact vs S. '
        'Cross E with V at peer K, and E with K at own V. Transfer change from peer E to own E if R>.75 and lower>.60. '
        'Dominance requires R>.5, signed lower>.5, gain>=.1 lower>0 on single and double, 10/11, both frames and both precisions. '
        'Each single group or band also requires last marginal R>.5 signed lower>.5. Other groups descriptive. '
        'Track top relative to natural target and NV, exact recovery zero disagreements. Column ranking = sum by frame of squared local change times O column norm squared. No causal or identity claims from ranking. '
        '4000 family draws seed4475 CUDA2700s 72MiB.',
        dict(arms=val.NAMES,groups='8x5',layers=[23,28,34,40],O='column local squared contribution'),
        ['p4506_terminal.py','p4506_entry.py','p4506_value.py'],True)
def run(q,s):save99(D,q,REF06);val.trace(D,q)
def checks(q):
    with np.load(D/'sources.npz') as z:
        c,p=val.layout(q)
        need(np.array_equal(z['cut'],c) and np.array_equal(z['part'],p),'suffix')
        need(np.array_equal(z['scheme'],np.stack([val.masks(l) for l in range(23,40)])),'grid')
        need(np.array_equal(z['naturalE'],[0,27,28]) and np.array_equal(z['naturalK'],[0,3]),'E K')
    return entry.matches(D,[(0,1),(1,11),(2,17),(3,15),(27,13)])
def report_columns():
    with np.load(D/'columns.npz') as z:
        a=z['energy'].astype(float);x=z['raw'];w=z['O2']
        need(np.allclose(x*w[:,None],a) and np.isfinite(a).all() and a.min()>=0,'energy')
        out={}
        for f,fr in enumerate(FRAMES):
            energy=a[:,f];v=energy.sum();s=energy.ravel()
            peak=[]
            for idx in np.argsort(-s,kind='stable')[:16]:
                b0,c=divmod(int(idx),5120);h,r=divmod(c,128)
                peak.append(dict(block=b0+23,head=h,column=c,group=h//5,Vrow=h//5*128+r,share=float(s[idx]/v)))
            denom=z['total'][:,680*f:680*(f+1)].astype(float).sum()
            out[fr]=dict(top=peak,group=(energy.reshape(17,8,-1).sum((0,2))/v).tolist(),
                         layer=(energy.sum(1)/v).tolist(),netOverSum=float(denom/v))
    return out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rep=dict(anchor=checks(q),columns=report_columns());out=[];data=np.load(D/'scores.npz')
    rep['top'],tab=entry.outcome(q,D,val.NAMES,1)
    for mode in ['native','tail32']:
        x=data[mode][:,:,:11].argmax(-1)
        for i,name in enumerate(val.NAMES):
            rep['top'][mode][name]['vsNV']=int((x[:,i]!=x[:,2]).sum())
    for title,y in views05(data):
        for j,fr in enumerate(FRAMES):
            for tag in ['single','double']:
                key=title+'_'+fr+'_'+tag;r=rep[key]={}
                v=[segment(y[:,i]-y[:,1],j,tag) for i in range(32)]
                t=v[2];zero=np.zeros_like(t)
                for i,ctrl,last in [(4+g,11 if g!=7 else 10,12+g) for g in range(8)]+[
                    (20,21,21),(21,20,20),(22,29,29),(23,30,30),(24,31,31),(25,26,None)]:
                    z=r[val.NAMES[i]]=entry.cell(q,t,v[i],v[ctrl])
                    if last is not None:
                        z['last']=entry.cell(q,t,t-v[last],zero)
                        if i not in [20,21]:z['pass']=bool(z['pass'] and z['last']['pass'])
                for name,a in [('groupSum',v[4:12]),('posSum',v[20:22]),('bandSum',v[22:25])]:
                    r[name]=entry.cell(q,t,sum(a),zero)
                for name,t0,x0 in [('transferV',v[28]-v[27],v[2]),('transferK',v[0]-v[28],v[3]-v[2])]:
                    z=r[name]=entry.cell(q,t0,x0,zero)
                    z['pass']=bool(z['R'][0]>.75 and z['R'][1]>.60)
                for k,z in r.items():out.append(dict(target=key,arm=k,R=z['R'][0],lower=z['R'][1],gain=z['gain'][0],passed=z['pass']))
    if first:cpu_log(D)('complete',1,1)
    return rep,tab,out
if __name__=='__main__':launch06(ROOT,design,run,score,prior,True)
