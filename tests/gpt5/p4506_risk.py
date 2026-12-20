"""Risk triage of existing color interventions. Supplier's own natural answers are held out of scores."""
from p4506_base import *
ROOT=BASE/'risk';D=ROOT/'local'
def prior():prior06()
def design():
    return plan06(__file__,'risk','不给目标植物自然答案时，能否仅凭交换后的分差标记高风险题',
        '完整前文交换或只补后文值后，首二色分差过小的题容易同目标植物的自然答案不一致。该分差比交换前接收题分差更适合复核排序。',
        '复用两精度 plain。每种问法在 680 题内取最小分差的 136 题，原接收分差和长度差对照。同分按题序。另冻结 0.25，逐题核对首二差的必要误差下界。目标植物的自然答案只用于事后验收。',
        'Not blind. Post-intervention triage, not intervention prediction. For C and NV separately require >=20 conflicts per frame, >=75% covered in fixed 20% budget, '
        'gain in recall >=.1 and family lower >0 vs both pre-margin and absolute token length difference. N secondary. '
        'Require both frames and native and tail32. No certified safe edits unless zero false negatives. Fixed .25 post gap reported separately. '
        '4000 draws by family seed4475 CPU900s 72MiB.',dict(fraction=.2,threshold=.25))
def run(q,s):save99(D,q,REF06)
def flag(x):
    sel=np.zeros(len(x),bool)
    for i in (0,680):
        pick=np.argsort(x[i:i+680],kind='stable')[:136]+i
        sel[pick]=True
    return sel
def screen(pre,candidate,length):
    return dict(post=flag(margin(candidate)),pre=flag(margin(pre)),length=flag(-abs(length-length[np.arange(N)^2])),
                cutoff=margin(candidate)<=.25)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=testrows(q);n=lengths(q)[1];rep={};out=[];tab=[]
    for mode in ['native','tail32']:
        x=old06(mode)
        for k in ['C','NV','N']:
            a=x[k];gate=screen(x['origin'],a,n);b0=x['target']
            mismatch=a.argmax(-1)!=b0.argmax(-1)
            err=np.linalg.norm(center(a)-center(b0),axis=-1)
            need((np.sqrt(2)*err[mismatch]+1.e-8>=margin(a)[mismatch]).all(),'gap bound')
            for i,r in enumerate(rows):
                tab.append(dict(case=mode+'_'+k+'_'+r['case_id'],name=r['noun'],peer=rows[i^2]['noun'],
                    gap=float(margin(a[i])),error=float(err[i]),miss=bool(mismatch[i]),**{p:bool(b[i]) for p,b in gate.items()}))
            for j,fr in enumerate(FRAMES):
                tag='_'.join([mode,k,fr]);key=rep[tag]={}
                def sumfam(y):return one99(y,j).reshape(85,-1).sum(1).astype(float)
                den=sumfam(mismatch);T=int(den.sum());need(T>0,'conflicts')
                count={nm:sumfam(mismatch&sel) for nm,sel in gate.items()}
                for nm,hit in count.items():
                    z=key[nm]=dict(total=T,selected=int(one99(gate[nm],j).sum()),captured=int(hit.sum()),
                                    remain=int(T-hit.sum()),recall=ratio(hit,den,fam(q)))
                    out.append(dict(target=tag,arm=nm,total=T,selected=z['selected'],captured=z['captured'],left=z['remain']))
                diff=key['gain']={nm:ratio(count['post']-count[nm],den,fam(q)) for nm in ['pre','length']}
                key['passed']=bool(T>=20 and key['post']['recall'][0]>=.75 and all(a[0]>=.1 and a[1]>0 for a in diff.values()))
    if first:cpu_log(D)('complete',1,1)
    return rep,tab,out
if __name__=='__main__':launch06(ROOT,design,run,score,prior,False)
