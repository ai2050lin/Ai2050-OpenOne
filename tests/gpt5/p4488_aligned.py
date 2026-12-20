"""Single-query forecasts from pre-part name features and from terminal readout factors."""
from p4488_common import *
import p4488_record as rec,p4488_predict as oldp
from p4488_predict import regression,identity,weights,parts
ROOT=BASE/'aligned';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='2169f1830bba01d83e07808f9fc4010d7316484950204d9524e21cfe90c5391f'
MODE=['embed','end15','mean15','meanV','prior','selection','value','actual','adjacent','query','length','spell']
def prior():
    parent_check();checkmod(rec,PAR);checkmod(oldp,'ca9b644ef9f0e52471016d011fdea755d216234945d0b35663fb34696c611f11')
def design():
    return protocol(__file__,'aligned','修正前缀索引后从单题物名前缀预报后段乘积写入及颜色变化',
        '保留名称词片的值向量，固定部位与长度条件下的读入比例，仍可预报单题物种端的响应。',
        '学名俗名混合开发，按部位分开核岭，读入选择、内容、位置、邻头、嵌入、词形和名称平均态比较。无实测配对作为输入。',
        'P4487 exposed, train only 47 genera separate from target families. Each test record independently '
        'predicts proxy mixed down write and single-deletion centered hue change. Row normalized, centered '
        'by dev inputs, intercept and ridge .25, one model per part. Primary prior = two heads values '
        'using developer conditional token probabilities and total masses (piecewise length interpolation, '
        'no query). Require R>.10 and gain>=.05 with positive family lower vs zero, mean embedding, '
        'length, spelling and selection only on single-record down AND interaction for both frames. '
        'Test output criterion separately. Also mean name hs15, terminal readouts, neighboring heads, '
        'actual assignment within each same genus via hidden 2x2 match, tie half. Identity requires '
        '>=.75, gain>=.10 vs spelling and embedding lower>0 both. 4000 family bootstrap seed4475. CPU 900s.',
        dict(record=PAR,features=MODE,invalid='ca9b644ef9f0e52471016d011fdea755d216234945d0b35663fb34696c611f11',correction='map unique physical name prefix to its own flower and fruit, no individual repeat'),['p4488_single.py','p4488_record.py','p4488_predict.py'])
def features(q):
    x=np.load(rec.D/'mean15.npy').reshape(-1,5120)
    def key(r):return tuple(r['ids'][:r['spans']['N'][-1]+1])
    anchors=[r for r in q['cases'] if r['field']=='flower']
    lut={key(r):i for i,r in enumerate(anchors)}
    need(len(x)==len(anchors)==len(lut),'prefix cardinality')
    order=np.array([lut[key(r)] for r in q['cases']])
    need(np.array_equal(order, np.tile(np.arange(len(x)).reshape(-1,4),(1,2)).ravel()),'prefix index')
    for k,v in oldp.features(q):
        if k=='mean15':v=x[order].astype(float)
        if k in ['mean15','end15','embed','meanV','spell','length']:
            need(np.array_equal(v,v[np.arange(TOTAL)^4]),'causal '+k)
        yield k,v
def run(q,s):
    save(D/'superseded.json',dict(replaces='predict',scope='mean15 all outcomes',cause='repeated each row instead of repeating the four-name block',reference=s['invalid']))
    save(D/'source.json',dict(grid=digest(q),parent=PAR))
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('load',0,len(MODE)+1)
    part,_=parts(q);f=fam(q)
    X=np.load(rec.D/'scores.npy')
    effect=center(X[:,rec.idx('single')])-center(X[:,0])
    down=np.concatenate([f64(np.load(rec.D/f'write{l}.npy',mmap_mode='r')[:,1]) for l in BLOCKS[:3]],1)
    out={};matched={};saved={};table=[];stats=[]
    def analyze(k,z,pred,target,name):
        for frame,ix in panels():
            a=target[ix];u=pred[ix.start-DEV:ix.stop-DEV]
            for tag,x,y in [('single',a,u),('interaction',cross(a),cross(u))]:
                label=frame+'_'+name+'_'+tag
                den=(flat(x)**2).sum(1)
                error=(flat(x-y)**2).sum(1)
                v=out.setdefault(label,dict(zero=den));v[k]=error
    for j,(k,x) in enumerate(features(q)):
        need(k==MODE[j],'order')
        z,w=regression(x,part)
        guess=w@effect[:DEV]
        saved[k]=guess
        for frame,ix in panels():matched.setdefault(frame,{})[k]=identity(z[ix])
        analyze(k,z,guess,effect,'logit')
        analyze(k,z,w@down[:DEV],down,'down')
        log(k,j+1,len(MODE)+1)
    report={};ref=['zero','embed','length','spell','selection']
    for label,errs in out.items():
        den=errs['zero'];methods={}
        for k,v in errs.items():
            R=ratio(den-v,den,f)
            gain=ratio(v-errs['prior'],den,f)
            methods[k]=dict(R=R,gain_prior=gain)
            stats.append(dict(metric=label,method=k,R=R[0],low=R[1],high=R[2],gain=gain[0],lower=gain[1]))
        report[label]=dict(methods=methods,passed=methods['prior']['R'][0]>.1 and
            all(methods[k]['gain_prior'][0]>=.05 and methods[k]['gain_prior'][1]>0 for k in ref))
        saved[label]=np.stack(list(errs.values()))
    for label,v in matched.items():
        data={}
        for k,a in v.items():
            data[k]=dict(correct=float(a.sum()),rate=ratio(a,np.ones(len(a)),f),
                  gains={ref:ratio(a-v[ref],np.ones(len(a)),f) for ref in ['embed','spell']})
            data[k]['passed']=data[k]['rate'][0]>=.75 and all(r[0]>=.1 and r[1]>0 for r in data[k]['gains'].values())
        report[label+'_identity']=data
        for i in range(len(f)):
            table.append(dict(frame=label,family=str(f[i]),genus=q['cases'][DEV+8*i]['genus'],
                           **{k:float(a[i]) for k,a in v.items()}))
    if first:np.savez(D/'pred.npz',**saved)
    check=np.load(D/'pred.npz')
    need(all(np.array_equal(check[k],v) for k,v in saved.items()),'replay')
    log('done',len(MODE)+1,len(MODE)+1)
    return report,table,stats
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
