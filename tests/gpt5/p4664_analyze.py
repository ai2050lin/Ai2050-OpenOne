from p4664_base import *
from math import comb
import csv,sys

design=read(old/'design.json')
objects=[design['items'][i] for i in design['targets']]
labels=np.array([a['group'] for a in objects])
roles=['newline','article','modifier','color','is','name']
windows=['14-19','20-25','26-31','32-39']
def sample_weights(groups):
    names=np.unique(groups)
    counts=np.random.default_rng(4664).multinomial(len(names),np.full(len(names),1/len(names)),5000)
    return counts@(np.asarray(groups)[None,:]==names[:,None])
weights=sample_weights(labels)
def check(d):
    for k,h in read(d/'done.json').items():
        assert sha(d/k)==h,k
def marg(x,gold):
    ids=np.broadcast_to(gold,x.shape[:-1])[...,None]
    return np.take_along_axis(x,ids,-1)-x
def rms(x):
    return np.linalg.norm(x,axis=-1)/np.sqrt(10)
def shaps(loss,n):
    result=[]
    for j in range(n):
        value=sum((loss[k]-loss[k|(1<<j)])/(n*comb(n-1,k.bit_count()))
                  for k in range(2**n) if not k&(1<<j))
        result.append(value)
    assert np.max(abs(sum(result)-loss[0]+loss[2**n-1]))<1e-7
    return np.array(result)
def interval(delta,denom):
    a=delta.mean(0)
    b=denom.mean(0)
    low,high=np.percentile((weights@a)/(weights@b),[2.5,97.5])
    return [float(a.mean()/b.mean()),float(low),float(high)]
def evaluate(tag):
    check_write(B,1<<27)
    d=B/(tag[0]+'1')
    check(d)
    data=np.load(d/'scores.npz')
    y=data['pos'].astype(float).reshape(76,2,2,38,11)
    route=data['route'].astype(float).reshape(2,18,2,2,38,11)
    lengths=np.load(d/'length.npy').reshape(2,2,38)
    truth=np.array([o['gold']for o in objects])
    ref=marg(y[63],truth)
    report={}
    records=[]
    for j,q in enumerate(['typical','usual']):
        v=(marg(y,truth)-ref)[:,:,j]
        vr=(marg(route,truth)-ref)[:,:,:,j]
        e=rms(v)
        r=rms(vr)
        base=e[0]
        sv=shaps(e,6)
        single=np.array([base-e[1<<i] for i in range(6)])
        omitted=np.array([e[63^(1<<i)] for i in range(6)])
        def frac(delta):return interval(delta,base)
        def pct(a):return np.round(np.array(a)*100,2)
        slots={}
        for i,role in enumerate(roles):
            slots[role]=dict(single=frac(single[i]),leave_bad=frac(omitted[i]),shapley=frac(sv[i]))
        groups={str(k):frac(base-e[k]) for k in range(64)}
        curves=[]
        for iq in range(2):
            a=r[iq]
            contributions=shaps(a,4)
            curves.append(dict(relative=[frac(a[0]-b) for b in a],
                shapley=[frac(h) for h in contributions],
                drop=[frac(a[15^(1<<i)]-a[15]) for i in range(4)],
                gap26=[frac(contributions[2]-contributions[i]) for i in (0,1,3)]))
        # Reusable residual vectors for combination tests, normalized by full change.
        single_effect=sum(v[1<<i]-v[0] for i in range(6))
        nonlinear=float(np.linalg.norm(single_effect+v[0])/np.linalg.norm(v[0]))
        interaction=v[0]-v[31]-v[32]+v[63]
        pairs={}
        for a in range(6):
            for b in range(a+1,6):
                mask=(1<<a)|(1<<b)
                pairs[roles[a]+'+'+roles[b]]=frac(base-e[mask]-single[a]-single[b])
        parts={}
        length=lengths[:,j]
        for size in [2,3]:
            mask=length==size
            rows={}
            for k in range(1,(1<<size)-1):
                other=((1<<size)-1)^k
                rows[str(k)]=[float(z[mask].mean()/base[mask].mean()) for z in
                    [base-e[63+k],e[69+other]]]
            equally=np.mean([e[k] for k in range(32) if k.bit_count()==size],axis=0)
            rows.update(n=int(mask.sum()),name=float(single[5][mask].mean()/base[mask].mean()),
                        equal_question=float((base-equally)[mask].mean()/base[mask].mean()))
            parts[str(size)]=rows
        out=dict(base=float(base.mean()),accuracy=int((y[63,:,j].argmax(-1)==truth).sum()),
                 slots=slots,groups=groups,pairs=pairs,read=curves,pieces=parts,
                 excess_others=frac(e[16]-e[15]),excess_all_over_color=frac(e[8]-e[31]),
                 color_over_last=frac(e[16]-e[8]),color_over_rest=frac(e[23]-e[8]),
                 name_question=frac(e[31]+e[32]-base),
                 residual=nonlinear,interaction_norm=float(np.linalg.norm(interaction)/np.linalg.norm(v[0])),
                 sum_single=frac(single.sum(0)),flip=[int((row[:,j].argmax(-1)!=y[63,:,j].argmax(-1)).sum()) for row in y[:64]],
                 languages=[(1-e[k].mean(1)/base.mean(1)).tolist()for k in (8,15,16,31,32)])
        report[q]=out
        for lang in [0,1]:
            for i,obj in enumerate(objects):
                records.append([q,lang,obj['names'][lang],obj['group'],base[lang,i],*single[:,lang,i],*sv[:,lang,i],
                                *[e[k,lang,i]for k in (15,31,32)],*(r[0,0]-r[0])[:,lang,i]])
        print(tag,q,'single LOO Shap',pct([np.stack([z.mean() for z in a])/base.mean() for a in [single,omitted,sv]]))
        print('Q4-last, all-color, joint',pct([out['excess_others'],out['excess_all_over_color'],out['name_question']]))
        print('late Shap',pct([[h[0]for h in a['shapley']]for a in curves]))
        print('pieces',str(parts)[:310])
    write(B/(tag+'_report.json'),report)
    with (B/(tag+'_by_target.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow(['prompt','lang','item','family','base',*roles,*['shap_'+k for k in roles],
                    'othersError','tailError','nameError',*[f'late_{i}' for i in range(18)]])
        w.writerows(records)
if __name__=='__main__':evaluate(sys.argv[1])
