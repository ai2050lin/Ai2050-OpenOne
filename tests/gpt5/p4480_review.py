"""Post-run diagnostic of prediction specificity, false alarms and exposure. No fitting."""
import p4480_bridge as br
from p4480_bridge import (relay,exp,tan,flow,gpu,pred,paths,t0,ctl,sent,fit,LAST,BASE,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    make,dataset,HEAD,base,center,masks,TAGS)
ROOT=BASE/'review';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='8a8c5ba379b06b487ae9b105fc636ade03b35e98ac0ceb80c4200c41b50f83e9'
RULE=('Diagnostic after all previous outcomes. Do not adjust any ranking or threshold. Did pooled performance '
 'survive within-dyad same-organ and name-format differences? Count every predicted supplied-name loss and actual '
 'false alarm. Closed choice among 11 group scores (ties abstain), not lexical generation. For old whole mask '
 'use sum of locked two derivatives, not two true outcomes. R=1-SSE/change energy. Count original strict flower '
 'losses and inspect fixed prior Deinandra conjugens and neighbor. No fresh subjects. CPU 1 GiB 900s.')
def design():
    q=dataset(sent)
    pl,_,s=make(__file__,'review','P4480 扣除同色同属近邻的共同变化，核对颜色、误认和误报',
      '总体分数预测可能掩盖同色两物之间的差异。','做同对差分，比较封存预测与两种分段遮蔽及旧整段干预。',RULE,q,
      dict(seed=4475,parent=REF,forecast=file_sha(tan.D/'locked.npz')),tan.EXTRA+['p4480_tangent.py','p4480_cuda.py','p4480_causal.py','p4480_relay2.py','p4480_bridge.py'],
      False,[28,30,33,34,40],'Only stored fields, natural and intervened terminal readouts.')
    pl['dataset'].update(id='p4480-review',exposure='All previously exposed P4478-4480.')
    pl['analysis']['method_version']='p4480-review-v1';pl['acquisition']['capture']['readouts']=['answer']
    validate_plan(pl);return pl,q,s
def prior():
    need(file_sha(br.D/'index.json')==REF,'bridge')
    for m in [tan,exp,flow,br]:b.prior(m)
def run(q,s):
    log=logger(D,900);log('review',0,1)
    save(D/'questions.json',q);log('done',1,1)
def unique(x):
    return np.where((x==x.max(1,keepdims=True)).sum(1)==1,x.argmax(1),-1)
def hits(x,y):
    return dict(actual=int(x.sum()),predicted=int(y.sum()),hit=int((x&y).sum()),false=int((~x&y).sum()),miss=int((x&~y).sum()))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];a=dict(np.load(tan.D/'locked.npz'));real=np.load(exp.D/'identity.npy')
    base0=np.load(sent.D/'main_address.npz')
    x=f64(base0['x']);fam=np.array([v['family'] for v in rows])
    jx=relay.partners(rows)['neighbor'];left=np.arange(len(rows))%4<2
    test=flow.prev.test_forecast
    report={};tab=[];stats=[]
    for j,k in enumerate(['end','early','full']):
        part=exp if j<2 else flow
        idx=exp.loc(k) if j<2 else flow.I['N']
        y=center(np.load(part.D/'scores.npy')[:,[0,idx]])
        data=np.load(part.D/'block34.npz')
        actual=np.stack([np.diff(f64(data[key][:,[0,idx]]),axis=1)[:,0] for key in ['gate','up','z']],1)
        if j<2:
            estimate=a['estimate'][j];color=a['color'][j];truth=real[:,j+1]
        else:
            dx=a['dx'].astype(float).sum(0)
            estimate=tan.forecast(q,x,dx[None])[0];color=a['color'].astype(float).sum(0)
            truth=np.load(flow.D/'identity.npy')[:,idx]
        gap=y[:,1]-y[:,0]
        res=report[k]={}
        for label,start,stop in [('all',0,680),('flower',0,340),('fruit',340,680)]:
            scale=res[label]={};ix=np.arange(start,stop)
            ok=real[ix,0,1]>0
            correct=(truth[ix,1]<=0)&ok;warning=(estimate[ix,4]<=0)&ok
            lost=hits(correct,warning);lost['at_risk']=int(ok.sum())
            lost['joint']=int(((truth[ix,2]==estimate[ix,5])&correct&warning).sum())
            scale['alias']=lost
            orig=unique(y[ix,0]);meas=unique(y[ix,1]);guess=unique(y[ix,0]+color[ix])
            stable=(orig>=0)&(meas>=0)&(guess>=0)
            groups=hits((meas!=orig)&stable,(guess!=orig)&stable)
            groups['n']=int(stable.sum())
            groups['joint']=int(((guess==meas)&(meas!=orig)&stable).sum())
            scale['panel']=groups
            for tag,A,P in [('z',actual[:,2:3],estimate[:,2:3]),('u',actual[:,1:2],estimate[:,1:2]),('color',gap,color)]:
                for stat in ['raw','paired']:
                    sel=ix if stat=='raw' else ix[left[ix]]
                    def cut(v):return v[sel] if stat=='raw' else v[sel]-v[jx[sel]]
                    r0=test(cut(A),cut(P),np.zeros_like(cut(A)),fam[sel])['R']
                    scale[stat+tag]=r0
                    stats.append(dict(span=k,subset=label,readout=tag,contrast=stat,n=len(sel),R=r0[0],lo=r0[1],hi=r0[2]))
        for i,v in enumerate(rows):
            tab.append(dict(id=v['case_id'],name=v['noun'],field=v['field'],span=k,actual=actual[i].tolist(),
              predicted=estimate[i,:3].tolist(),top=unique(y[i,:]).tolist(),guess=int(unique(y[i:i+1,0]+color[i:i+1])[0]),
              alert=bool(real[i,0,1]>0 and estimate[i,4]<=0),lost=bool(real[i,0,1]>0 and truth[i,1]<=0)))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
