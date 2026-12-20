"""Quantify the effect of the source correction on individual answers, paired differences and winners."""
from p4505_base import *
import p4505_repair as rp
ROOT=BASE/'compare';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='0b599ab732236f36ce0e4b082ad393dd74fffe10513cc79b0947919db360b871'
def prior():prior05();checkmod(rp,PAR)
def design():
    return plan05(__file__,'compare','改正部位后，首位、单题、共同误差与双差还剩多少',
       '若部分交换额外撤销了部位切换，共同项与首位分歧会减少。单独换物名是否足够需重新判断。',
       '以修正前后同题同臂为配对，用完整两段为目标。按询问前后、原始分数、单题提示差、同属均值、物种差、双差及首位复算。保留四层同一部位对照和反例。',
       'Exposed. Correction should reduce squared single-response error and error of species pair average '
       'by >50% lower>0, and disagreements with full C by >50% both endpoints. Sufficient replacement '
       'requires R>.75 lower>.60 and .10 gain lower>0 vs other partial on single and double, plus no '
       'extra or missed 11-color winners. Report known21, old54/26, ties. For both frames, head doses, '
       'precisions and 10/11. Family4000 seed4475. CPU900s 72MiB.',dict(parent=PAR),
       ['p4505_'+k+'.py' for k in ['routing','bank','repair']])
def run(q,s):save99(D,q,PAR)
def slices05(v,d):
    return [sx.cube(v.reshape(N,16,2,-1),d)[i] for i in [0,2,4,6]]
def projections(q,old,new,arm,j):
    def targets(arr):
        r=views2(arr,j);r['meanBoth']=pairmean(one99(arr,j));return r
    a,n,h,c=new
    need(np.array_equal(a,old[0]) and np.array_equal(c,old[3]),'unaltered')
    z={}
    t,p,b,u=[targets(x-a) for x in [c,new[arm],new[3-arm],old[arm]]]
    for k,y in t.items():
        v=z[k]=measure05(q,y,p[k],b[k])
        def sq(x):return (flat(x)**2).sum(1)
        e=sq(y-p[k]);g=sq(y-u[k]);norm=sq(y)
        v['previous']=ratio(norm-g,norm,fam(q))
        v['reduced']=ratio(g-e,g,fam(q))
        v['half']=bool(v['reduced'][0]>.5 and v['reduced'][1]>0)
    err=p['single']-t['single']
    z['single']['commonFraction']=ratio(sq(pairmean(err)),sq(err),fam(q))
    return z
def topdata(q,v,old,d,tag,rep,tab,known,f,g):
    a,n,h,c=slices05(v,d);_,b,w,_=slices05(old,d)
    z=dict(self=a,N=n,S=h,C=c,oldN=b,oldS=w)
    for j,label in enumerate(['before','after']):
        top={k:t[:,j,:11].argmax(1) for k,t in z.items()}
        tie=np.logical_or.reduce([(t[:,j,:11]==t[:,j,:11].max(1,keepdims=True)).sum(1)>1 for t in z.values()])
        block=tag+'_'+label;r=rep[block]={}
        for name,mask in [('all',np.ones(N,bool)),('known',known),('bad54',f),('repeat26',g)]:
            s0=ep.summary(top,tie,mask);r[name]=s0
            for k in ['N','S']:
                prev=top['old'+k]!=top['C'];now=top[k]!=top['C']
                s0[k].update(old=int((mask&prev).sum()),fixed=int((mask&prev&~now).sum()),
                             new=int((mask&~prev&now).sum()),half=bool((mask&now).sum()*2<(mask&prev).sum()))
        colors=q['design']['colors']
        for i,row in enumerate(testrows(q)):
            item=dict(case=block+'_'+row['case_id'],noun=row['noun'],known=bool(known[i]),tie=bool(tie[i]))
            for k,x in top.items():
                item[k]=colors[x[i]];item[k+'_margin']=float(z[k][i,j,10]-z[k][i,j,4])
            tab.append(item)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    f,g=risk04();ok=jt.rowsets(q)[np.arange(N)%680//8];rep={};out=[];tab=[]
    old=np.load(sx.D/'scores.npz');new=rp.merged()
    for (name,v),(name0,y) in zip(views05(new),views05(old)):
        need(name==name0,'paired')
        for j,d in enumerate(['direct','shared']):
            if name.endswith('eleven'):
                m=name.split('_')[0];topdata(q,new[m],old[m],j,m+'_'+d,rep,tab,ok,f,g)
            for u,fr in enumerate(FRAMES):
                tag=name+'_'+d+'_'+fr;r=rep[tag]={}
                for side,k in enumerate(['N','S'],1):
                    t=r[k]=projections(q,slices05(y,j),slices05(v,j),side,u)
                    for typ,w in t.items():
                        out.append(dict(target=tag,arm=k,level=typ,R=w['R'][0],old=w['previous'][0],reduction=w['reduced'][0],strong=w['strong'],half=w['half']))
    if first:cpu_log(D)('done',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
