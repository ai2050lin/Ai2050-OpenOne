"""Repair P4491 comparison using semantic donor IDs verified against each stored head."""
from p4491_base import *
import p4491_factor as factor,p4491_transfer as orig
from p4491_transfer import signs
ROOT=BASE/'matched';D=ROOT/'local';PF=ROOT/'preflight.json'
AUD='105a5b44177f79315cb605dc0ecfc47ff6d8cabff16958be5dc211292eb08e23'
def prior():
    orig.prior()
    need(file_sha(BASE/'audit.json')==AUD,'primary')
    for mod in [orig,factor]:checkmod(mod,read(BASE/'audit.json')['stages'][mod.ROOT.name]['index'])
def design():
    return plan91(__file__,'matched','按物种与名称类型核定两位异名供体，校正异名对照索引',
    '固定接收题和幅度，同物异名比同属他种异名更能复原颜色效应，出投影距离可预报胜者。',
    '按物种、名称类型、部位、问法核验供体，逐头校验所有干预向量。原预测不变，错配的比较对象由 neighborN 纠正为 otherN。仅复算。',
    'Correction after exposure, no retuning. Alias vs opposite-name-form congener otherN, '
    'same-form neighborN descriptive only. Preserve factor secondary R>.1 gain>=.05 lower>0 over '
    'matched otherN and roll, both unit and interaction. Keep transfer predictors unchanged, projected '
    'accuracy>=.60 gain>=.05 lower>0 vs every original baseline, both frames, both precision levels. '
    'Report true wins by name form, part, old subgroups, ties half. Family bootstrap 4000 seed4475. '
    'Original transfer labels and neighborN-as-alias claims invalid. CPU 900s 72MiB.',
    dict(source=AUD,correct=['aliasN','otherN']),['p4491_joint.py','p4491_factor.py','p4491_transfer.py','p4491_verify.py'])
def donors(q):
    rows=q['cases'][DEV:]
    def key(j,r):
        return j//680,r['genus'],r['field'],r['name']
    groups={}
    for i,r in enumerate(rows):groups.setdefault(key(i,r),[]).append(i)
    ret=[]
    for i,r in enumerate(rows):
        f,g,p,n=key(i,r);m='common' if n=='taxon' else 'taxon'
        def by(name,same):
            ix,=[j for j in groups[f,g,p,name] if (r['taxon']==rows[j]['taxon'])==same]
            return ix
        ret.append([by(m,True),by(n,False),by(m,False)])
    ret=np.array(ret)
    need(np.array_equal(ret,np.arange(len(rows))[:,None]^np.arange(1,4)),'ordering')
    for l in HEAD:
        ds=np.load(factor.D/f'd{l}.npy')
        z=actual(l,q)[DEV:];amp=np.linalg.norm(z,axis=1,keepdims=True)
        for j,tag in enumerate(['alias','neighbor','other']):
            w=z[ret[:,j]]
            need(np.array_equal(w.astype('f'),ds[factor.idx(tag)-3]),'donor')
            need(np.allclose(amp*pair.unit(w),ds[factor.idx(tag+'N')-3],atol=1e-7,rtol=1e-6),'dose')
    return ret
def run(q,s):
    save(D/'source.json',dict(grid=digest(q),audit=AUD))
    np.save(D/'donors.npy',donors(q))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('start',0,4)
    don=donors(q);need(np.array_equal(don,np.load(D/'donors.npy')),'ids')
    p0=orig.predictors(q);a=np.load(orig.D/'forecasts.npz')
    need(all(np.allclose(a[k],v,rtol=1e-10,atol=1e-10) for k,v in p0.items()),'prediction drift')
    s0=np.load(factor.D/'scores.npz');f=fam(q);groups=labelsets(q)
    out={};tab=[];summary=[];gaps={};log('targets',1,4)
    for key,raw in s0.items():
        y=center(raw)
        def err(k):return ((y[:,factor.idx(k)]-y[:,factor.idx('v')])**2).sum(1)
        gaps[key]=err('otherN')-err('aliasN')
    for i,frame in enumerate(FRAMES):
        sl=slice(i*HOLD,(i+1)*HOLD);r=out[frame]={}
        idx0=np.arange(HOLD)//8*2+np.arange(HOLD)%4//2
        classify=lambda x,y:(1+signs(x)*signs(y))*.5
        r['precision']=aggregate(classify(gaps['native'][sl],gaps['tail32'][sl]),f)
        for mode,g0 in gaps.items():
            g=g0[sl];hit={k:classify(x[sl],g) for k,x in p0.items()}
            scores={k:aggregate(v,f) for k,v in hit.items()}
            gains={k:aggregate(hit['projected']-v,f) for k,v in hit.items() if k!='projected'}
            stable=aggregate(classify(g,g0[np.arange(sl.start,sl.stop)+HOLD*(1-2*i)]),f)
            sub={k:float(hit['always'][v[idx0]].mean()) for k,v in groups.items()}
            x=center(s0[mode][sl])
            effects={k:x[:,1]-x[:,factor.idx(k)] for k in ['v','aliasN','otherN','neighborN','roll']}
            same=((effects['neighborN']-effects['v'])**2).sum(1)-((effects['aliasN']-effects['v'])**2).sum(1)
            bins={j:np.arange(HOLD)%2==v for v,j in enumerate(['taxon','common'])}
            bins.update(flower=np.arange(HOLD)%8<4,fruit=np.arange(HOLD)%8>=4)
            sub.update({k:float(hit['always'][v].mean()) for k,v in bins.items()})
            ev={k:stats(effects['v'],effects['aliasN'],effects[k],f) for k in ['otherN','roll']}
            good=all(t['passed'] for item in ev.values() for t in item.values())
            same_win=aggregate((1+signs(same))/2,f)
            r[mode]=dict(factor=ev,alias_pass=good,form_control=same_win,ties=int((signs(g)==0).sum()),scores=scores,gains=gains,stable=stable,subgroups=sub,
                  passed=bool(scores['projected'][0]>=.60 and all(v[0]>=.05 and v[1]>0 for v in gains.values())))
            summary.append(dict(frame=frame,mode=mode,alias_pass=good,vsSame=same_win[0],**{k:v[0] for k,v in scores.items()},stable=stable[0],**sub))
        log(frame,2+i,4)
    for j,row in enumerate(q['cases'][DEV:]):
        tab.append(dict(case=row['case_id'],name=row['noun'],field=row['field'],alias=q['cases'][DEV+don[j,0]]['noun'],
                         rival=q['cases'][DEV+don[j,2]]['noun'],**{k:float(x[j]) for k,x in {**p0,**gaps}.items()}))
    log('done',4,4)
    return out,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
