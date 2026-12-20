"""Nested orthogonal projections of the full prefix swap and the error of a partial swap."""
from p4504_base import *
import p4504_suffix as sx,p4504_endpoint as ep
ROOT=BASE/'energy';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='a3c9d22f7475775c185c876ea8531f9418b6d9c0df167f007845b07866fc3a2e'
SUB='d1c8ad627dc9daea8782c3cf8bab75ac174c15f19bc9fa69ca7bd6a1c8bdc127'
BAD='647e119dbb11b76d4f364d9866cd53aa586f4a02ca57e7d163fb63cce92e2504'
def prior():
    need(file_sha(BASE/'cancel'/'local'/'index.json')==BAD,'stopped')
    prior04();checkmod(ep,PAR);checkmod(sx,SUB)
def design():
    return plan04(__file__,'energy','首位分歧与高双差恢复并存，逐层核算被抵消的误差',
       '若两种植物的名称与后续状态不匹配产生共同偏移，交换半段的误差可能主要在两种同向，物种相减会消掉它。',
       '只复用已保存的 16 个交换端点。对换整段的变化与单换近似误差都作正交投影，逐级保留去白、提示差、物种差、花果差并复核双差。',
       'Post-hoc exposed diagnosis, not a prediction. Paired squared residual energies must telescope and '
       'agree with suffix ten double R within 1e-7. Dominant discarded component requires removed share '
       'of original error >.50 and lower>.50 both frames, both doses and precisions. Report endpoint and '
       'single response R before species subtraction. Family4000 seed4475. CPU900s 72MiB.',
       dict(parent=PAR,source4=SUB,failed=BAD,repair='rename CSV block column for target energy collision'),['p4504_'+k+'.py' for k in ['engine','bank','risk','routes','dose','fixed','identity','suffix','endpoint','cancel']])
def run(q,s):save99(D,q,PAR)
def stack(a):
    # genus, part, species, register, before/after, hue
    z=a.reshape(85,2,2,2,2,11)
    yield 'full',z
    z=ten(z)
    yield 'ten',z
    for k,i in [('response',4),('species',2),('double',1)]:
        z=z-z.mean(i,keepdims=True)
        yield k,z
def cubes(d):
    for mode in ['native','tail32']:
        v=center(np.load(sx.D/'scores.npz')[mode]).reshape(N,16,2,11)
        for j,k in enumerate(['direct','shared']):
            h=sx.cube(v,j)
            for b,fr in enumerate(FRAMES):
                yield '_'.join([mode,k,fr]),[one99(h[i],b) for i in [0,2,4,6]]
def energy(z):return (flat(z)**2).sum(1)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    tab=[];out=[];rep={};f=fam(q);ref=read(sx.D/'conclusion.json')
    for tag,(a,n,h,c) in cubes(D):
        mode,k,fr=tag.split('_');r=rep[tag]={}
        for arm,b in [('N',n),('S',h)]:
            y=energy(next(stack(c-a))[1]);e=energy(next(stack(b-c))[1])
            old=y;prev=e;z=r[arm]={}
            for (key,t),(_,p) in zip(stack(c-a),stack(b-a)):
                u=energy(t);v=energy(t-p)
                need(np.all(v<=prev+1e-8) and np.all(u<=old+1e-8),'nested')
                w=z[key]=dict(R=ratio(u-v,u,f),residual=ratio(v,e,f),target=ratio(u,y,f),
                               removed=ratio(prev-v,e,f),removedTarget=ratio(old-u,y,f))
                w['major']=bool(w['removed'][1]>.5)
                out.append(dict(block=tag,arm=arm,level=key,**{k0:g[0] for k0,g in w.items() if k0!='major'},major=w['major']))
                for i in range(85):tab.append(dict(case=tag+'_'+arm+'_'+key+'_'+str(i),den=float(u[i]),err=float(v[i])))
                old=u;prev=v
            check=ref[mode+'_ten_'+k+'Only_'+fr+'_double'][arm]['R'][0]
            need(abs(check-z['double']['R'][0])<1e-7,'endpoint reduction')
    if first:cpu_log(D)('done',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
