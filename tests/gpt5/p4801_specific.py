"""Post hoc specificity audit. Fixed groups, independent of recipient ranking."""
import p4801_run as engine
from p4801_run import *
def audit_arms():
    return {key:'00'for key in ['natural','shared7','only9884','only7','remove24','replayAll']+[m+str(i) for m in 'PI'for i in range(11)]}
def prep(doc,*args):
    a=prepare(doc,*args);bank=doc['dictionary']
    sets=bank['pos']+[l[:8]for l in bank['neg']]
    a['fixed']=gpu(sets)
    a['mode']=gpu([list(audit_arms()).index(r['arm'])for r in doc['rows']])
    return a
def audit_unit(b,j,sl,A,z,raw,tr):
    c=A['base'][sl];mode=A['mode'][sl]
    x=z[:,0];idx=ar(len(x))[:,None]
    pi=A['fixed'][(mode-6).clamp(min=0)]
    sel=A['teams'][c,:3].flatten(1)
    pick=t.where((mode>=6)[:,None],pi.repeat(1,3),sel)
    g,u=raw[:,0].chunk(2,-1)
    g=t.nn.functional.silu(g[idx,pick]);u=u[idx,pick]
    a=x[idx,pick];e=float(abs(a-g*u).max());assert e<.01;tr['gateErr']=max(tr['gateErr'],e)
    ix=ar(24)[None];m=mode[:,None]
    block=((m==1)&(ix>16))|((m==2)&(ix!=16))|((m==3)&(ix<=16))|(m>=4)
    y=t.where(block,0.,a)
    y=t.where(m==5,A['z'][c[:,None],pick],y)
    # Write only one copy of each fixed group. Other cases use 24 distinct units.
    for i in (0,8,16):
        part=slice(i,i+8);ids=pick[:,part]
        x[idx,ids]=t.where((m>=6)&(i>0),x[idx,ids],y[:,part])
    tr['unit'].append(cpu(t.stack([g,u,a,y],1)))
if __name__=='__main__':
    if 'seal'in sys.argv:
        assert not (R/'supp.json').exists()
        write(R/'supp.json',links([src/'p4801_specific.py',R/'specific.md',R/'lock.json',R/'route/done.json']))
    else:
        verify(R/'supp.json')
        engine.arms=audit_arms;engine.prepare=prep;engine.intervene=audit_unit;engine.stage='specific';engine.go('glm')
