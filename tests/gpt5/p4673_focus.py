"""Diagnostic checks for focus following, change of list order and context-specific rescue."""
from p4673_metrics import *

def analyze(tag):
    doc,p=load(tag)
    z=doc["natural"]
    view=labels[:,[0,1]]
    diff=outer!=inner
    # Use scalar interior minus exterior evidence. Same-object pairs in identical frames.
    i=np.arange(num)
    value=lambda x:x[i,inner]-x[i,outer]
    signed=np.stack([value(z[:,k]) for k in range(33)],1)
    a=signed[:,0]
    b=signed[:,1]
    c=signed[:,32]
    report={}
    report["base"]=dict(n=int(diff.sum()),shift=float((b-a)[diff].mean()),
            swapped=float((b-c)[diff].mean()),order=float((c-a)[diff].mean()),
            both=int(((a<0)&(b>0)&diff).sum()),
            allThree=int(((a<0)&(b>0)&(c<0)&diff).sum()),
            winnersAll=int(((z[:,0].argmax(1)==outer)&(z[:,32].argmax(1)==outer)&(z[:,1].argmax(1)==inner)&diff).sum()))
    orig=z[:,:2].argmax(2)
    for arm in ["c1","c2","c3","c4","c5","c6","c7","f1","f2","f3"]:
        x=doc[arm]
        shifted=(value(x[:,0])-a+b-value(x[:,1]))/2
        change=orig[:,0]!=orig[:,1]
        report[arm]=dict(shift=float(shifted[diff].mean()),
            changed=int(change.sum())*2,
            toOther=int(((x[:,:2].argmax(2)==orig[:,::-1])&change[:,None]).sum()))
    for source in ["zero","true","wrong"]:
        before=doc[source][:,:2]
        after=doc["q"+source]
        report["Q_"+source]=dict(before=int((before.argmax(2)==view).sum()),
            after=int((after.argmax(2)==view).sum()),
            change=int((after.argmax(2)!=before.argmax(2)).sum()))
    w=z[:,:32].argmax(2)
    alias_equal=(w[::2]==w[1::2])
    report["crossName"]=dict(n=alias_equal.size,agree=int(alias_equal.sum()),
        inner=int(alias_equal[:,1::2].sum()),outer=int(alias_equal[:,::2].sum()))
    report["pred"]={}
    for k in ["tail","h8_add","h8_joint"]:
        m=margin(p[k],labels)
        true=margin(z[:,:32],labels)
        effect={}
        for j,label in enumerate(factors):
            ix=np.flatnonzero((np.arange(32)&(1<<j))==0)
            other=ix+(1<<j)
            pred=m[:,other]-m[:,ix]
            observed=true[:,other]-true[:,ix]
            effect[label]=dict(R=R(pred-observed,observed),sign=float((pred*observed>0).mean()))
        report["pred"][k]=effect
    records=[]
    for n in range(96):
        r=dict(name=panel[n//2]["names"][n%2],outer=colors[outer[n]],inner=colors[inner[n]],
               normal=colors[orig[n,0]],switch=colors[orig[n,1]],order=colors[z[n,32].argmax()],
               m0=a[n],m1=b[n],m32=c[n])
        for k in ["c1","c2","c3","c4","c5","c6","c7","f1","f2"]:
            r[k]=colors[doc[k][n,0].argmax()]
            r[k+"Margin"]=float(value(doc[k][:,0])[n])
        records.append(r)
    save(tag+"_focus.csv",records)
    write(B/(tag+"_focus.json"),report)
    print(tag,report["base"],report["crossName"])
    for x in ["c1","c2","c3","c4","f1","f2"]:
        print(x,report[x])

if __name__=="__main__":
    for tag in sys.argv[1:]:
        analyze(tag)

