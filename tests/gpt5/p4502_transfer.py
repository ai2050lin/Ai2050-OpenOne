"""P4502 block design with explicit treatment axis for both name registers in the double."""
from p4502_block import *
import p4502_block as initial
ROOT=BASE/'transfer';D=ROOT/'local';PF=ROOT/'preflight.json'

def design():
    return plan02(__file__,'transfer','共用减量及首位分歧中 B34 整层前馈、单元 9998 和其余列的双向置换',
       'B34 的整层前馈对相同减量有可测的双向贡献。第 9998 单元单列若为关键部件，需胜过同剂量错位，并能解释花果差及同属双差。',
       '保留 B34 残差，在减量前后及平均前后各做一次双向移除与补回。分别用全前馈、单列及余项，配对循环移位，核量化后能量和首位结果。',
       'Exposed. Whole or single-column transfer must yield R>.10 with gain >=.05 lower>0 over corresponding '
       'rolled vector on part and double, both frames, directions, precisions and 10/11 scores per total '
       'or gap endpoint. Require aggregate actual MLP output delta norm ratio to roll .95..1.05 per frame. '
       'Dominance needs projection lower>.5 too. Rest descriptive. Report left-right gap winners switched '
       'to donor and new disagreements descriptively. Prior anchor first15 exact BF16 tail error <1e-4. '
       '4000 family draws seed4475. CUDA 2700s 72MiB.',
       dict(parent=PAR,anchors=CORE,terms=list(map(list,TERMS)),roll=1,unit=9998),
       ['p4502_block.py','p4502_network.py','p4502_warning.py'],True)
def run(q,s):
    from unittest.mock import patch
    with patch.object(initial,'D',D):initial.run(q,s)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw,err=nw.compare(D,ANCHORS)
    rep=dict(anchor=err,winners={},dose={});out=[];tab=[]
    log=cpu_log(D) if first else lambda *a:None
    for i,mode in enumerate(['native','tail32']):
        dose=np.load(D/'dose.npz')[mode].astype(float)
        need(np.isfinite(dose).all() and dose.shape==(N,20,4) and dose[:,:,3].max()==0,'pre-hook equality')
        x=raw[mode];rep['winners'][mode]=winners(x)
        for j,fr in enumerate(FRAMES):
            totals=one99(dose,j).sum(0)
            for p,key in enumerate(LABELS):
                for d in [0,1]:
                    block='_'.join([mode,key,fr,str(d)])
                    scale=rep['dose'][block]={}
                    for k,c in [('whole','roll'),('unit','rollunit')]:
                        a,b=totals[index(p,k,d)-4,:3],totals[index(p,c,d)-4,:3]
                        scale[k]=np.sqrt(a/b).tolist()
                        need(abs(scale[k][0]-1)<1e-5,'norm')
                    for space,v in [('ten',ten(center(x))),('eleven',center(x))]:
                        for tag in ['single','part','double']:
                            target=block+'_'+space+'_'+tag
                            a=rep[target]={}
                            u=np.moveaxis(segment(v,j,tag),-2,1);t=u[:,p]-u[:,2]
                            terms={k:u[:,p]-u[:,index(p,k,d)] if d==0 else u[:,index(p,k,d)]-u[:,2] for k in TYPES}
                            for k,c in [('whole','roll'),('unit','rollunit'),('rest','whole')]:
                                z=a[k]=fit01(q,t,terms[k],terms[c])
                                z['qualified']=bool(k!='rest' and .95<=scale[k][1]<=1.05 and z['R'][0]>.10
                                    and z['gain'][0]>=.05 and z['gain'][1]>0)
                                z['dominant']=bool(z['qualified'] and z['signed'][1]>.5)
                                out.append(dict(target=target,arm=k,R=z['R'][0],signed=z['signed'][0],control=z['simple'][0],
                                                passed=z['qualified'],dominant=z['dominant']))
        log(mode,i+1,2)
    for i,r in enumerate(testrows(q)):
        row=dict(case=r['case_id'],noun=r['noun'])
        for mode in ['native','tail32']:
            names=CORE+[LABELS[p]+'_'+k+str(d) for p,k,d in TERMS]
            row.update({mode+'_'+name:q['design']['colors'][n] for name,n in zip(names,raw[mode][i,:,:11].argmax(-1))})
        tab.append(row)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
