"""Frozen P4454 causal endpoints on natural full-vocabulary first tokens and red-white contrasts."""
import numpy as np
from p4454_contract import ARMS,MATCH,TARGET,cap,need


def hue(scores,choices):
    mapper={x:i for i,c in enumerate(choices) for x in c}
    return np.array([mapper.get(int(r[11]),-1) if r[13]>r[14] else -1 for r in scores])


def compare(delta):
    """Each delta is the realized four-prompt interaction on one arm."""
    base=delta['base']
    s=1 if base>0 else -1
    loss=(base-delta['off'])*s
    single=max(abs(base-delta[f'ko{i}']) for i in range(MATCH))
    norm=max(abs(base-delta[f'norm{i}']) for i in range(MATCH))
    rescued=(delta['rescue']-delta['drop51'])*s
    placebo=abs(delta['other_rescue']-delta['drop51'])
    group=(base-delta['drop51'])*s
    dose=min((delta['half']-delta['off'])*s,(base-delta['half'])*s,(delta['boost']-base)*s)>=-0.25
    return dict(I=delta,loss=loss,fraction=loss/abs(base) if base else None,
        max_natural=single,max_equal=norm,rescue=rescued,rescue_control=placebo,
        rescue_fraction=rescued/group if group>0 else None,
        attenuation=bool(base and loss>=0.25*abs(base)),dose=dose,
        specificity=loss>max(single,norm)+0.25,restoration=rescued>0 and rescued>=0.5*loss and rescued>placebo+0.25)


def metrics(q,scores,raw,z,norms,controls,edits):
    rows=q['cases']
    colors=q['design']['choices']
    ids=[v for a in colors for v in a]
    keys={(r['item'],r['form'],r.get('role_form',r['form']),r['order'],r['role']):i for i,r in enumerate(rows)}
    need(len(keys)==len(rows)==416 and scores.shape==(len(ARMS),416,16) and raw.shape==(len(ARMS),416,48),
         'coverage')
    need(np.isfinite(scores).all() and np.isfinite(raw).all(),'finite')
    need(np.array_equal(scores[0],scores[1]) and np.array_equal(raw[0],raw[1]),'sham scores')
    selected=[i for i,r in enumerate(rows[:248]) if r['item']>=0 and r['role']<2]
    equal=[]
    for j,u in enumerate(controls['matched']):
        step=cap.as_float(edits['norm'+str(j)][1]).ravel().astype(float)-z[:,u]
        equal.append(float(np.linalg.norm(step[selected])*norms[u]/
                           (np.linalg.norm(z[selected].astype(float)[:,TARGET])*norms[TARGET])))
    within=sum(0.8<=controls['stats'][str(i)]['relative']<=1.25 for i in controls['matched'])
    calibrated=within>=4 and all(.98<=v<=1.02 for v in equal)
    gap=raw[:,:,ids.index(1151)].astype(float)-raw[:,:,ids.index(5782)].astype(float)
    cases={}
    for a,b in [(0,6),(9,17)]:
        for frame in range(2):
            for term in range(2):
                for order in ('NP','PN'):
                    sel=[keys[i,frame,term,order,r] for i in (a,b) for r in (0,1)]
                    value=gap[:,sel]@np.array([1.,-1.,-1.,1.])
                    data=compare(dict(zip(ARMS,value.tolist())))
                    data.update(rows=sel,primary=frame==term==0)
                    cases[f'{a}_{b}_{frame}_{term}_{order}']=data
    gates={k:sum(x[k] for x in cases.values() if x['primary']) for k in
           ['attenuation','dose','specificity','restoration']}
    emissions=np.array([hue(x,colors) for x in scores])
    top=np.where(scores[:,:,13]>scores[:,:,14],scores[:,:,11],-1).astype(int)
    groups=np.where((scores[:,:,:11]==scores[:,:,:11].max(2,keepdims=True)).sum(2)==1,scores[:,:,:11].argmax(2),-1)
    gold=np.array([r['gold'] for r in rows])
    counts={}
    for f in range(2):
        for t in range(2):
            for order in ('NP','PN'):
                sel=np.array([keys[i,f,t,order,r] for i in range(20) for r in range(2)])
                sub={}
                for j,name in enumerate(ARMS):
                    ok=emissions[j,sel]==gold[sel]
                    was=emissions[0,sel]==gold[sel]
                    pair=ok.reshape(-1,2).all(1)
                    both=was.reshape(-1,2).all(1)
                    sub[name]=dict(correct=int(ok.sum()),lost=int((was&~ok).sum()),gained=int((~was&ok).sum()),
                        both=int(pair.sum()),pairs_lost=int((both&~pair).sum()),pairs_gained=int((~both&pair).sum()),
                        group_correct=int((groups[j,sel]==gold[sel]).sum()),
                        top_changed=int((top[j,sel]!=top[0,sel]).sum()),
                        hue=int((emissions[j,sel]>=0).sum()),ties=int((top[j,sel]<0).sum()))
                counts[f'{f}_{t}_{order}']=sub
    guards={}
    for kind,sel in [('whole',[i for i,r in enumerate(rows) if r['role']==2]),
                     ('anonymous',[i for i,r in enumerate(rows) if r['item']<0])]:
        guards[kind]=dict(n=len(sel),changes={arm:int((top[j,sel]!=top[0,sel]).sum()) for j,arm in enumerate(ARMS)})
    return dict(calibration=dict(natural_in_range=within,relative_equal=equal,valid=calibrated),primary=gates,
            passed=calibrated and all(x==4 for x in gates.values()),cases=cases,counts=counts,guards=guards)
