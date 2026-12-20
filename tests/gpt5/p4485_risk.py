"""Follow-up: retention of genus-specific output and attributable losses, not orthographic transfer alone."""
import p4485_forecast as fc,p4485_read as rd,p4485_span as sp,p4485_cross as cr
from p4485_forecast import *
ROOT=BASE/'risk';D=ROOT/'local';PF=ROOT/'preflight.json'
def design():
    return init(__file__,'risk','跨名检验的强基线与逐题保护复算',
        '异名可能主要补回同属共性。若恢复个体信息，去掉同属共性仍应降低误差，两个名称方向都应受益。',
        '把正确和错配补回信号平均作同属基准，比较剩余误差、两名称方向、有效花题和首二名差距。',
        'Post-hoc exploratory diagnostic. No new model runs or selection. Cross NP panels separately. '
        'Relative squared error reduction for donor rescue vs zero and vs averaged output with its false match, '
        'species contrasts separately for taxon and common, 4000 family bootstrap seed4475. Compare rank of '
        'precomputed sensitivity vs first-token top gap for changes on shallow whole-name intervention. Exact '
        'answers, losses saved vs new, and simultaneous pair damages are descriptions, no edit verdict. '
        'Retrieve real example 20-23, flower/fruit, across all stages. CPU 600s.',
        cr.design()[1],dict(previous_indexes=[file_sha(mod.D/'index.json') for mod in (rd,sp,cr)]),
        ['p4485_forecast.py','p4485_read.py','p4485_span.py','p4485_cross.py'])
def prior():
    fc.prior()
    for mod in [rd,sp,cr]:b.prior(mod)
def run(q,s):
    log=logger(D,600);log('replay',0,1)
    save(D/'sources.json',dict(q=digest(q),parents=s['previous_indexes']));log('ready',1,1)
def first_choice(mod):
    a=np.load(mod.D/'scores.npy')
    return b.color(a.reshape(-1,16),read(mod.D/'questions.json')).reshape(a.shape[:2])
def risk():
    q=fc.cases();a=np.load(fc.D/'locked.npz')
    pick=first_choice(sp);v=pick[:,0]
    elig=np.array([i<340 and row['gold']==v[i] for i,row in enumerate(q['cases'])])
    report={};change=pick[:,sp.loc('all')]!=v
    def auc(x,y):
        w=x[y,None]-x[~y];return float(np.mean((w>0)+.5*(w==0)))
    norm=lambda x:np.linalg.norm(x,axis=-1)
    scores=dict(margin=-a['margin'],old=norm(a['guess'][:,2]),mass=a['mass'].sum(1),
         value=a['amp'].sum(1),pulse=norm(a['pulse']),length=a['n'])
    report['auc']={k:[auc(y,change),auc(y[elig],change[elig])] for k,y in scores.items()}
    for k in ('free','kv','qkv','z','qkvz'):
        flip=pick[:,sp.loc('all',k)]!=v
        report[k]=dict(changed=int(flip.sum()),saved=int((change&~flip).sum()),new=int((~change&flip).sum()),
         eligible=int(elig.sum()),lost=int((elig&flip).sum()),restored=int((elig&change&~flip).sum()),
         harmed=int((elig&~change&flip).sum()),pair_both=int((flip.reshape(-1,4)[:,:2]&flip.reshape(-1,4)[:,2:]).sum()))
    return report
def test(rows,x,pick):
    n=len(x)//8;f=np.array([u['family'] for u in rows[:4*n:4]])
    diff=lambda y:(y.reshape(2,n,2,2,-1)[:,:,0]-y.reshape(2,n,2,2,-1)[:,:,1]).transpose(1,0,2,3)
    goal=diff(x[:,0]-x[:,3]);stats=[];out={}
    for k,v in [('alias','false'),('same','neighbor'),('aliasz','falsez')]:
        u=x[:,cr.idx(k)]-x[:,3];w=x[:,cr.idx(v)]-x[:,3]
        pred=diff(u);pooled=diff((u+w)*.5);report={}
        for label,j in [('taxon',[0]),('common',[1]),('both',[0,1])]:
            fields=[y[:,:,j].reshape(n,-1) for y in (goal,pred,pooled)]
            report[label]=flow.prev.test_forecast(*fields,f)
        out[k]=report
    ok=np.array([row['field']=='flower' and row['gold']==pick[i,0] for i,row in enumerate(rows)])
    pre=pick[:,0]!=pick[:,3]
    for i,k in enumerate(cr.ARMS):
        flip=pick[:,0]!=pick[:,i]
        stats.append(dict(groups=n,arm=k,loss=int((flip&ok).sum()),saved=int((~flip&pre&ok).sum()),
          new=int((flip&~pre&ok).sum()),change=int(flip.sum()),pre=int(pre.sum()),
          recover=int((pre&~flip).sum()),harm=int((~pre&flip).sum())))
    return out,stats
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    report=dict(shallow=risk());tab=[];stats=[]
    need(read(D/'sources.json')==dict(q=digest(q),parents=s['previous_indexes']),'audit')
    picks={mod:first_choice(mod) for mod in (rd,sp,cr)}
    x=center(np.load(cr.D/'scores.npy'))
    for name,sl in [('different',slice(0,376)),('same',slice(376,1056))]:
        v,r0=test(q['cases'][sl],x[sl],picks[cr][sl])
        report[name]=v;stats+=r0
    old=fc.cases()['cases']
    for i,row in enumerate(old):
        j=i+376
        need(all(row[k]==q['cases'][j][k] for k in ['taxon','noun','field']),'aligned')
        def detail(mod,u):return {k:HUES[v] if v>=0 else 'undetermined' for k,v in zip(mod.ARMS,picks[mod][u])}
        tab.append(dict(i=i,noun=row['noun'],taxon=row['taxon'],field=row['field'],
            reference=HUES[row['gold']] if row['field']=='flower' else None,
            read=detail(rd,i),span=detail(sp,i),cross=detail(cr,j)))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
