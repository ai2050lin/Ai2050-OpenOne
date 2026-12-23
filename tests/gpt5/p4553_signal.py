"""Same common-name query, different scientific contexts. Do not conflate contrast, actual slots and truth."""
from p4553_base import *
from p4549_material import tri
def sets53(items):
    def f(k):return np.array([v[k]for v in items])
    ch=f('changed');same=f('same')
    masks=dict(all=ch,changedSame=ch&same,changedDiff=ch&~same,plain=ch&f('plain'),listLength=ch&f('matchList'),cueLength=ch&f('matchCue'),
        lengths=ch&f('matchCue')&f('matchList'),new=ch&np.array([min(v['subj'])>=164 for v in items]),freshFam=ch&~f('priorMain'),
        fullClear=ch&f('allClear'),other=~ch)
    for k,m in masks.items():
        if not m.any():continue
        v=[items[i]for i in np.flatnonzero(m)]
        yield dict(group=k,**meta49(v)),m,group49(v)
def reads(q,n):
    x=q.astype(float).reshape(n,2,2,2,-1,2,8,2)
    u=x[...,0].mean(-1)
    return signed(u),u*np.array([[1,-1],[-1,1]])[None,None,:,:,None,None],x[...,1].mean((2,3,6))
def run(d,store):
    docs=read(D/'natural/local/inputs.json');items=docs['test'];n=len(items)
    z=np.load(D/'natural/local/field.npz');a=roster53()['bank'];pos={v['id']:j for j,v in enumerate(a)}
    ids=np.array([[pos[k]for k in v['subj']]for v in items]);gold=np.array([v['gold']for v in items])
    solo=classify(z['alone'][:,:11]).reshape(len(a),6)
    scores=z['pairs'][:,:11].reshape(n,2,2,2,11);top=classify(scores)
    ok=top==gold[:,None,None,:];correct=ok.all((1,2,3))
    D0,slots,mass=reads(z['qk'],n);y=D0[:,:,0];hit=score49(y)
    stable=(y>1.e-11).all(1);absolute=(slots[...,0,:]>1.e-11).all((1,2,3))
    simple=np.zeros((n,2))
    for i,v in enumerate(items):
        for r in range(2):
            s=[tri(w[r])for w in v['names']];q=[tri(w[2])for w in v['names']]
            simple[i,r]=sum((1 if j==k else -1)*len(s[j]&q[k])/max(len(s[j]|q[k]),1)for j,k in np.ndindex(2,2))
    basic=score49(simple)
    baseline=solo[ids,4]
    rows=[];joint=[];small=[]
    for tag,m,agg in sets53(items):
        active=m&(gold[:,0]!=gold[:,1])
        for r,h in np.ndindex(2,2):
            pred=hit[m,r,h];cur=slots[m,r,:,:,0,h];ref=hit[m,r,1]
            t=dict(**tag,reg=r,head=h,all4=int(ok[m,r].all((1,2)).sum()),right=int(ok[m,r].sum()))
            v=dict(pair=pred,vsCtrl=pred-ref,vsTri=pred-basic[m,r],slot=score49(cur).mean((1,2)),four=(cur>1e-11).all((1,2)),
                D=y[m,r,h],mass=mass[m,r,0,h],accuracy=ok[m,r].mean((1,2)),vsAlone=ok[m,r].mean((1,2))-(baseline[m]==gold[m]).mean(1))
            rows.append(summary49(t,agg,v))
        t=dict(**tag,stable=int(stable[m,0].sum()),stableCtrl=int(stable[m,1].sum()),absolute=int(absolute[m,0].sum()),absoluteCtrl=int(absolute[m,1].sum()),
            eight=int(correct[m].sum()),both=int((correct[m]&stable[m,0]).sum()),different8=int(correct[active].sum()),all6=int((solo[ids[m]]==gold[m,:,None]).all((1,2)).sum()))
        v=dict(agree=stable[m,0],adv=stable[m,0]*1.-stable[m,1],bothSlot=absolute[m,0],slotGap=absolute[m,0]*1.-absolute[m,1],
            shift=hit[m,1,0]-hit[m,0,0],flip=(top[m,0]!=top[m,1]).mean((1,2)),sameAnswer=(top[m,:,:,0]==top[m,:,:,1]).mean((1,2)))
        joint.append(summary49(t,agg,v))
    for i,v in enumerate(items):
        small.append(dict(i=i,names=v['names'],group=v['genus'],changed=v['changed'],gold=v['gold'],top=top[i].tolist(),D=y[i,:,0].tolist(),Dctrl=y[i,:,1].tolist(),pair=stable[i,0],absolute=absolute[i,0],all8=correct[i]))
    for name,table in [('order',rows),('joint',joint),('cases',small)]:check41(d,name+'.csv',table,store)
    pack(d,'selection.npz',dict(D=y,slots=slots[...,0,:],mass=mass[:,:,0],labels=gold,top=top,correct=correct,ids=ids,tri=simple),store)
    print('joint',joint[0])
if __name__=='__main__':
    calc(protocol('signal',dict(SPEC53,analysis='Profile natural behavior before mechanism interpretation. all=both changed; target common name identical. Prespecified two lists, 8 heads selected vs controls, assignment and all individual slots. test data comparison only. Competing names and the order of answers can differ in length. Report matched subsets. Same first isolated frame for no list.'),['signal'],['material','natural']),run)
