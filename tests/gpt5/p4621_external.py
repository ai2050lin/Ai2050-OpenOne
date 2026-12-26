from p4621_local import *
from scipy.stats import rankdata
def main():
    check_write(C,1<<24)
    d=ready('edit1');data=np.load(d/'scores.npz');arr=np.load(C/'edits.npz')
    q=arr['queries'];y=data['y'].astype(float)
    a=np.stack([y[:,:,:24],y[:,:,72:]])
    b=data['b'][612+q].astype(float)
    lab=np.load(C/'pred.npz')
    ids=lab['labels']
    def first(x):
        return np.where(q%12<8,x[...,:11].argmax(-1),11+x[...,11:].argmax(-1))
    now=first(a.transpose(0,2,1,3,4)).transpose(0,2,1,3)
    natural=first(b)
    change=now!=natural[None,:,None]
    def gather(z):
        r=np.take_along_axis(z,ids[None,:,None],axis=-1)
        return r[...,0]-r[...,1]
    diff=gather(a-b[None,:,None])
    anchor=gather(b[None,:,None])
    prem=lab['base'][None,:,None]
    events=(anchor+diff<0)&(anchor>=0)
    panel=read(C/'panel.json')
    receiver=np.array([[p['hold'][j//6]for j in range(24)] for p in panel])
    groups=families[receiver]
    report={};local=np.load(C/'local.npz')
    def ci1(x):return ci(x.reshape(51,-1).mean(1),test)
    def stat(g,metric):
        # secondary one-way receiver-cluster analysis
        nums=np.array([metric.transpose(0,2,1)[g==f].mean() for f in np.unique(g)])
        return [nums.mean(),*np.quantile(nums[boot(len(nums))].mean(1),[.025,.975])]
    def auc(p,h):
        n=h.sum()
        if not n or n==h.size:return None
        return float((rankdata(p.ravel())[h.ravel()].sum()-n*(n+1)/2)/(n*(h.size-n)))
    def detection(pred,flag,score):
        return dict(pred=count(pred),n=count(flag),tp=count(pred&flag),fp=count(pred&~flag),auc=auc(score,flag))
    wins=[]
    for m,tag in enumerate(['dual','expanded']):
        h=change[m]
        st=report[tag]={}
        localResult,ok=reportAligned(local['scores'][m*2],local['base'])
        qualified=ok&~h.any(2)
        wins.append(qualified)
        st.update(total=count(h),parts=[count(h&((q//4%3==i)[:,None,:])) for i in range(3)],
            affected=count(h.any(2)),joint=count(qualified),two=count(qualified.all(1)),ids=test[qualified.all(1)].tolist(),
            qualified=count(qualified[local['eligible']]),raw=ci1(h.astype(float)),zero=float(np.sqrt(summary((diff[m]**2).mean((1,2)),test))))
        print(tag,st)
        for j,k in enumerate(['prior','lex','embed','hs8','hs19','derivative']):
            p=lab['pred'][j,m]
            error=(p-diff[m])**2
            risk=-prem[0]-p
            pred=risk>0
            st[k]=dict(rms=float(np.sqrt(summary(error.mean((1,2)),test))),fixed=detection(pred,events[m],risk),
                actual=detection(pred,h,risk),knownBase=detection((anchor[0]+p<0)&(anchor[0]>=0),events[m],-anchor[0]-p))
            if j==0:prior=error
            if j==1:lex=error
            if j>=2:st[k].update(againstPrior=ci1(prior-error),againstLex=ci1(lex-error),againstZero=ci1(diff[m]**2-error))
            print(k,round(st[k]['rms'],3),st[k]['actual'])
        # Secondary signed margin using old-new axis when source and recipient target agree.
        pred=lab['alt'][m]
        sel=(new[receiver]==new[test,None])&(q%12<4)
        old=g[receiver];tgt=new[receiver]
        diff2=a[m]-b[:,None]
        label=lambda t:np.take_along_axis(diff2,t[:,None,:,None],axis=-1)[...,0]
        actual=label(old)-label(tgt);b5=data['b'][q]
        margin=np.take_along_axis(b5,old[...,None],axis=-1)[...,0]-np.take_along_axis(b5,tgt[...,None],axis=-1)[...,0]
        st['oldnew']=dict(rms=float(np.sqrt(((actual-pred)**2).transpose(0,2,1)[sel].mean())),zero=float(np.sqrt((actual**2).transpose(0,2,1)[sel].mean())),
            actual=detection(((pred+margin[:,None])<0)[np.broadcast_to(sel[:,None],h.shape)],h[np.broadcast_to(sel[:,None],h.shape)],(-pred-margin[:,None])[np.broadcast_to(sel[:,None],h.shape)]))
    delta=change[1].astype(float)-change[0]
    report['contrast']=dict(editor=ci1(delta),receiver=stat(groups,delta),lossPerEdit=ci(delta.sum(-1).mean(1),test),
       common=count(change.all(0)),saved=count(change[0]&~change[1]),new=count(change[1]&~change[0]),nPairs=len(set(receiver.ravel())),nFamilies=len(set(groups.ravel())))
    print(report['contrast'])
    np.savez(C/'external.npz',changed=change,observed=diff,anchor=anchor,receiver=receiver)
    write(C/'external.json',report)
    with (C/'external.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(['method','pair','side','receiver','slot','q5_margin','pred_d','q7_d','old','after'])
        for m,tag in enumerate(['dual','expanded']):
            for z,r,j in np.ndindex(51,2,24):
                w.writerow([tag,test[z],r,receiver[z,j],q[z,j]%12,prem[0,z,0,j],lab['pred'][-1,m,z,r,j],diff[m,z,r,j],natural[z,j],now[m,z,r,j]])
if __name__=='__main__':main()
