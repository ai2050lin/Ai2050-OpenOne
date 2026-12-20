"""Replay projected head inputs in native and float-tail runs. Equal-amplitude controls."""
from p4500_base import *
import p4500_projection as pj
from unittest.mock import patch
ROOT=BASE/'replay';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='19c3eb65e4763b5e38f3a1298edbb4bc594121f8dfc69fe7f157a9c060a97205'
TEST=['base','self','v','own','B11','res23','pure23','direct23','changeV','changeK','changeQ','changeVK',
      'B11N','res23N','pure23N','direct23N','rollN','aliasN','otherN','aliasPred','otherPred','h28','h30']
idx=TEST.index
BAD='8e46767e1dae3235081a5b371d8713dc554a4a6932bfdc041c1efe957ed4feea'
def prior():
    prior00();checkmod(pj,PAR)
    need(file_sha(BASE/'intervene'/'local'/'index.json')==BAD,'failure')
def design():
    return plan00(__file__,'replay','将前段预报的传入量实际送回两个头，检验花果差能否沿原生路径恢复',
    '预测内容已改善，换成原生接收端后同属花果双差应优于 B11、整段回归、原生直接行。等范数诊断剥离强弱。',
    '冻结 P4500 projection 的逐题信号，重用原模型 23 条件装置，检查真实换值、自身、异名与同属异名锚点和接收端非线性。',
    'Old Qwen3-14B 1360. Terminal pinned subtract predicted D. Primary raw res23 vs B11, pure23, direct23 '
    'on centered native ten natural minus v. Species and double both frames R>.1 gain>=.05 lower>0. '
    'Secondary same with each vector matched to actual head norm vs controls plus roll. Norm-matched '
    'arms require realized RMS .95..1.05 per head and frame. P4491 base,self,v,aliasN,otherN native '
    'first 15 exact and FP32-tail <1e-4. Report FP32-tail and switch rates separately. No factual edit, '
    'no novel species. 4000 family resamples seed4475. CUDA2700s 72MiB.',
    dict(projection=PAR,arms=TEST,failure=BAD,repair='freeze original anchor directory before redirecting outputs'),['p4500_intervene.py','p4500_ledger.py','p4500_capture.py','p4500_projection.py'],True)
def signals(q,l):
    h=list(HEAD).index(l);sl=slice(128*h,128*(h+1))
    p=np.load(pj.D/'forecast.npz')
    z={k:p[k][:,sl] for k in TEST[4:12]}
    w,pi,V,T,m,mt,Q=[v[DEV:] for v in packet(l,q)]
    a=z['own']=np.einsum('ij,ijk->ik',m[:,:1]*w[:,0],V-T)
    size=np.linalg.norm(a,axis=1,keepdims=True)
    for k in TEST[4:8]:z[k+'N']=size*unit0(z[k])
    z['rollN']=np.roll(z['res23N'],1,1)
    for name,j in [('alias',1),('other',3)]:
        ids=np.arange(N)^j
        z[name+'N']=size*unit0(a[ids])
        z[name+'Pred']=size*unit0(z['res23'][ids])
        ref=np.load(live.ROOT/'local'/f'd{l}.npy')[live.idx(name+'N')-3]
        need(np.array_equal(z[name+'N'].astype('f'),ref),'matched')
    for u in HEAD:z['h'+str(u)]=z['res23'] if u==l else z['B11']
    return np.stack([z[k] for k in TEST[3:]]).astype('f')
@threadpool_limits.wrap(limits=3)
def run(q,s):
    need(len(TEST)==live.L,'arms')
    prepared={l:signals(q,l) for l in HEAD}
    with patch.multiple(live,D=D,PAR=PAR,changes=lambda grid,l:prepared[l]):live.run(q,s)
def anchors():
    z=np.load(D/'scores.npz');ref=np.load(live.D/'scores.npz')
    for k in ['base','self','v','aliasN','otherN']:
        need(np.array_equal(z['native'][:,idx(k),:15],ref['native'][:,live.idx(k),:15]),k)
        need(np.max(abs(z['tail32'][:,idx(k)]-ref['tail32'][:,live.idx(k)]))<1e-4,'tail '+k)
    return z
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    z=anchors()
    tab=[];out=[];rep={'dose':{},'top':{}}
    for l in HEAD:
        need(np.array_equal(signals(q,l),np.load(D/f'd{l}.npy')),'signal')
        a=np.load(D/f'dose{l}.npy').astype(float)
        for j,fr in enumerate(FRAMES):
            e=one99(a,j)
            rep['dose'][str(l)+fr]={k:float(np.sqrt(e[:,idx(k)].sum()/e[:,idx('own')].sum())) for k in TEST[12:21]}
    ok=all(.95<=x<=1.05 for a in rep['dose'].values() for x in a.values())
    log('anchors',1,3)
    for i,m in enumerate(['native','tail32']):
        x=ten(center(z[m]))
        effects={k:x[:,0]-x[:,idx(k)] for k in TEST[2:]}
        for label,fn in metrics00():
            r=rep[m+'_'+label]={};a={k:fn(v) for k,v in effects.items()}
            for k in TEST[3:]:
                rr=r[k]=stats99(q,a['v'],a[k])
                if k in ['res23','res23N']:
                    ctl=['pure23','direct23','B11'] if k=='res23' else ['pure23N','direct23N','B11N','rollN']
                    rr['controls']={u:stats99(q,a['v'],a[k],a[u])['gain'] for u in ctl}
                    rr['all']=bool((k=='res23' or ok) and rr['R'][0]>.10 and all(t[0]>=.05 and t[1]>0 for t in rr['controls'].values()))
                out.append(dict(target=m+'_'+label,method=k,R=rr['R'][0],low=rr['R'][1],high=rr['R'][2],passed=rr.get('all')))
        log(m,i+2,3)
    a=z['native'][:,:,:11].argmax(2)
    for j,fr in enumerate(FRAMES):
        y=one99(a,j);flip=y[:,0]!=y[:,2]
        rep['top'][fr]={k:dict(flips=int(flip.sum()),restored=int((flip&(y[:,idx(k)]==y[:,2])).sum()),
               extra=int((~flip&(y[:,idx(k)]!=y[:,2])).sum())) for k in TEST[3:]}
    for i,row in enumerate(testrows(q)):
        tab.append(dict(case=row['case_id'],noun=row['noun'],**{k:q['design']['colors'][a[i,idx(k)]] for k in TEST}))
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
