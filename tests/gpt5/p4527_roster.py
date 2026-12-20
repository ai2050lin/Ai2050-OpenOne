"""Measure metadata support without consulting model responses."""
import p4524_base
from p4527_base import *
def roster27(q,log):
    data=readcsv16(N25);past=members25()
    history={v['code'] for v in past}
    fam={v['family']for v in readcsv16(M21)if v['scope']=='discovery'}
    eligible=[v for v in data if v['code']not in history and v['family']not in fam and v['kind']=='common'and v['disjoint']=='True']
    old=prev27();log('records',1,3)
    pairs,mask,_=mask27(eligible,seqs27(eligible),old)
    keep=set(pairs[mask['clean']].ravel())
    rows=[v for j,v in enumerate(eligible)if j in keep]
    pairs,masks,margin=mask27(rows,seqs27(rows),old)
    log('pairs',2,3)
    summary=[dict(scope=k,**count27(rows,pairs[mask]))for k,mask in masks.items()]
    need(len(rows)==len(set(v['code']for v in rows)) and len(rows)==summary[1]['species'],'unique entrants')
    archive20(N27,pairs=pairs,margin=margin,**masks)
    gate=summary[1]['genera']>=20 and summary[1]['families']>=10 and summary[3]['genera']>=20 and len(rows)<=1300
    flag=lambda k:sum(v[k]=='True'for v in rows)
    log('support',3,3)
    return dict(parent=len(data),prior=len(past),pool=len(eligible),n=len(rows),gate=gate,
        quality={k:flag(k)for k in ('strong','moderate','cross','bothOrgans')},rare=sum(v['color']not in ('white','yellow')for v in rows),
        previousFamilies=len(old[0]),prevDefinition='P4525 583 and P4515 2055 screen; some other panels can share families. New refers to this union only. No claim of new to pretraining.',
        panel=summary[:4],limit='Eligibility based on taxon metadata. No selection by color agreement or spell ranking. Exclude from training and reuse. Flower strength varies, no mature fruit labels.'),rows,summary
if __name__=='__main__':
    stage27(N27,roster27,'All remaining P4525 rows with common names, no shared tokens, unseen in capture and outside P4526 development families, at least one fresh valid congeneric partner. No model scores. Include weak flower annotation only for identity and forecast diagnostics, separate evidence thresholds for claims.')
