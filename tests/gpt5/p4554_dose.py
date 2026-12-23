"""Assess predictive repairs; score fidelity relative to early cut separated from behavioral recovery."""
from p4554_base import *
from p4554_repair import ARMS
from p4553_edge import KEYS
from p4553_signal import sets53
def sets54(items):
    return [(a,b,c)for a,b,c in sets53(items)if a['group']in ('all','changedSame','changedDiff','plain','cueLength')]
def run(d,store):
    sel,items,_=cases54();f=load54('repair')
    older=np.load(SRC53/'edge/local/field.npz')
    require(np.array_equal(sel,f['sel']),'cohort')
    a0=ARMS+['real','realNear','fixed','oracle']
    rows=[];cases=[];local=[]
    for name in ['score','fp']:
        mid=f[name][...,:11];old=older[name][...,:11]
        require(np.array_equal(mid[:,:2],old[:,:2]),'replay')
        x=np.concatenate([mid,old[:,[KEYS.index(k)for k in ['jac','near','fixed','oracle']]]],1)
        y=x.reshape(len(sel),2,2,2,len(a0),11).astype(float)
        v=deltas(y);e=sq(v-v[:,:,:1]);top=classify(y)
        gold=np.array([v['gold']for v in items])
        correct=top==gold[:,None,None,:,None]
        for tag,m,agg in sets54(items):
            for r in range(2):
                den=e[m,r,1];loss=e[m,r]
                for j,k in enumerate(a0):
                    tag1=dict(**tag,reg=r,read=name,arm=k)
                    base=correct[m,r,:,:,0];cut=correct[m,r,:,:,1];hit=correct[m,r,:,:,j]
                    counts=dict(all8=int(correct[m,:,:,:,j].all((1,2,3)).sum()),correct=int(hit.sum()),brokenByCut=int((base&~cut).sum()),rescued=int((base&~cut&hit).sum()),lost=int((base&~hit).sum()),newLoss=int((base&cut&~hit).sum()))
                    gauges={'vs'+z:(loss[:,a0.index(z)]-loss[:,j],den) for z in ['lin','near','uniform','real','fixed','only0','only1']}
                    rows.append(add(dict(**tag1,**counts),agg,dict(hit=hit.mean((1,2)),win=score49(den-loss[:,j])),dict(G=(den-loss[:,j],den),**gauges)))
        if name=='score':
            for i,r,j in np.ndindex(len(items),2,len(a0)):
                cases.append(dict(pair=sel[i],reg=r,arm=a0[j],top=top[i,r,:,:,j].tolist(),gold=gold[i].tolist(),loss=e[i,r,j]))
    for l in range(2):
        z=f['local'+str(l)].astype(float);pos=f['pos'+str(l)];b=pos[:,0]//8
        require(np.array_equal(pos[:,0],8*older['idx'+str(l)]+older['coord'+str(l)][:,0]),'native ids')
        require(np.array_equal(pos[:,1],older['coord'+str(l)][:,1]),'position map')
        for reg in range(2):
            k=pos[:,0]%8//4==reg
            def means(x):return np.bincount(b[k],x[k])/np.bincount(b[k])
            for j,name in enumerate(ARMS[2:6]):
                den,err,amp=[means(x)for x in z[:,j,:3].T]
                match=means(score49(z[:,j,4]*z[:,j,5]))
                local.append(add(dict(layer=l,reg=reg,arm=name,n=int(k.sum())),group49(items),dict(firstSign=match),dict(selectedR=(den-err,den),energy=(amp,den))))
    for name,values in [('loss',rows),('cases',cases),('local',local)]:check41(d,name+'.csv',values,store)
if __name__=='__main__':
    calc(protocol('dose',dict(SPEC,analysis="G=one minus weighted squared error ratio of centered 11-hue differences (mean over orders); baseline selected early cut. Local R is only on each selected support. True-value arms from previous phase. Display raw counts and family bootstrap, no new confirmation."),['dose','repair'],['repair']),run)
