"""P4503. Is B25 context-dependence reducible to one scalar or another name?"""
from p4503_base import *
ROOT=BASE/'interaction';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior03()
def design():
    return plan03(__file__,'interaction','五层交换的条件差能否用统一增益或同物异名直接预测',
     '其余四层切换前后的 B25 响应方向足够接近时，单一增益可预测后者。同物异名优于同属错名才支持跨名识别。',
     '复用 P4502 keys，比较 B25 后加与单换的差，按其余科拟合单标量，与无增益、同物异名、错配、另一问法比较。先冻结三种因果目标。',
     'Exposed. T=F(others)-F(all), A=F(none)-F(B25), I=T-A. For each of part and double fit single '
     'scale on other families same frame. Scalar suffices if R>.75 lower>.60, gain .10 lower>0 over A. '
     'For alias transfer require R>.5 lower>0 plus .10 gain lower>0 over congener other name and projection '
     'lower>.5. Check two wordings, both precisions, ten and eleven. Report I energy relative to T. '
     '4000 family draws seed4475. CPU900s 72MiB.',dict(anchors=[0,8,9,1],target='late B25 given other four'))
def run(q,s):save99(D,q,REF03)
def scale(q,t,a):
    f=fam(q);c=dot00(t,a);h=dot00(a,a)
    val=np.array([c[f!=k].sum()/h[f!=k].sum() for k in f])
    return (flat(a)*val[:,None]).reshape(a.shape),val
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    p=strata(q)
    rep=dict(positions=[np.unique(v).tolist() for v in [p[:DEV],p[DEV:DEV+680],p[DEV+680:]]]);tab=[];out=[]
    for mode,label,x in views03(np.load(keys.D/'scores.npz')):
        v=x[:,9]-x[:,1];u=x[:,0]-x[:,8];i=np.arange(N)
        data=np.stack([v,u,v[i^1],v[i^3],v[(i+680)%N]],1)
        for name,y in panels03(data):
            target=mode+'_'+label+'_'+name
            t,a,alias,wrong,frame=np.moveaxis(y,1,0)
            sc,slope=scale(q,t,a)
            z=rep[target]=dict(identity=fit01(q,t,a,np.zeros_like(t)),scaled=fit01(q,t,sc,a),
                   alias=fit01(q,t,alias,wrong),frame=fit01(q,t,frame,np.zeros_like(t)),
                   interaction=ratio(dot00(t-a,t-a),dot00(t,t),fam(q)),slope=[float(slope.min()),float(slope.max())])
            w=z['scaled'];z['scalePass']=bool(w['R'][0]>.75 and w['R'][1]>.60 and w['gain'][0]>=.10 and w['gain'][1]>0)
            z['aliasPass']=bool(passed03(z['alias']) and z['alias']['R'][1]>0)
            out.append(dict(target=target,single=z['identity']['R'][0],scalar=w['R'][0],alias=z['alias']['R'][0],wrong=z['alias']['simple'][0],
                            frame=z['frame']['R'][0],scalePass=z['scalePass'],aliasPass=z['aliasPass']))
            tab.extend(rows00(q,target,t,dict(single=a,scalar=sc,alias=alias,wrong=wrong,frame=frame),['single','scalar','alias','wrong','frame']))
    if first:cpu_log(D)('complete',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
