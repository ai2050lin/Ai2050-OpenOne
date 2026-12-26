from p4620_report import *
def rival(a):
    mask=np.eye(11)[g[test]]+np.eye(11)[new[test]]
    return np.where(mask[:,None,None].astype(bool),-np.inf,a)
def view(x):
    return np.stack([x[:,:,0::2],x[:,:,1::2]],2)
def err(x):
    return np.asarray(x**2).reshape(51,-1).mean(1)
def metrics():
    check_write(B,1<<24)
    f=np.load(B/'forecast.npz');e=np.load(B/'panel.npz')
    y=e['edited'][4];b=e['base']
    # shape pair, edited plant, name form, class
    def pick(z,i):return z[:,:,[i,i+2],:11]
    def val(x):return x[np.arange(51),:,:,new[test]]
    def bound(x):return val(x)-rival(x).max(-1)
    def allmargin(x):return np.minimum(bound(x),gain(x))
    def rate(x):return np.asarray(x).reshape(51,-1).mean(1)
    def seq(x,i):return x[:,:,[i,i+2],11]-x[:,:,[i,i+2],12]
    def shift(x,y):return np.stack([center(pick(x-y,i)) for i in [13,16,17]],3)
    obs=pick(y,12);truth=bound(obs);base=pick(b,12)
    impacts=shift(y,b)
    obsOrder=np.stack([seq(y,i)-seq(b,i)for i in (20,21)],3)
    ref=f['ref'].reshape(51,2,2,2).transpose(0,1,3,2)
    preOrder=np.stack([seq(b,i)for i in (20,21)],3)
    changed=((obsOrder+preOrder)>0)!=(preOrder>0)
    guard=np.stack([center(pick(b,i)) for i in [13,16,17]],3)
    actual=(guard+impacts).argmax(-1)!=guard.argmax(-1)
    report={};allerrors={}
    for k,pr,feat in zip(['prior','lex','embed','hs8','hs19'],f['prior'],f['extra']):
        target=pr[...,0,:];effect=pr[...,1:,:];pseq=feat[...,23:25]
        # predict the protected base from the owner-relative role of each name
        pre=np.stack([feat[:,::-1,:,0:11],feat[:,:,:,11:22],feat[:,::-1,:,11:22]],3)
        init=np.stack([feat[...,22],feat[:,::-1,:,22]],3)
        correct=rival(target).argmax(-1)==rival(obs).argmax(-1)
        flag=bound(target)<0;true=truth<0
        predicted=(pre+effect).argmax(-1)!=pre.argmax(-1)
        oswitch=((init+pseq)>0)!=(init>0)
        raw=dict(rival=rate(correct),boundary=err(bound(target)-truth),winner=err(allmargin(target)-allmargin(obs)),oldGap=err(gain(target)-gain(obs)),
            color=err(effect-impacts),order=err(pseq-obsOrder),change=err(bound(target)-bound(feat[...,:11])-(truth-bound(base))),
            differential=err((effect-effect.mean(1,keepdims=True))-(impacts-impacts.mean(1,keepdims=True))))
        allerrors[k]=raw
        comp={name:(float(summary(a,test)) if name=='rival'else float(np.sqrt(summary(a,test))))for name,a in raw.items()}
        def detection(p,t):
            return dict(actual=count(t),pred=count(p),tp=count(p&t),n=t.size)
        comp.update(top=count(correct),loss=detection(flag,true),thirdWin=detection(flag&(bound(target)<gain(target)),true&(truth<gain(obs))),
            harm=detection(predicted,actual),seqHarm=detection(oswitch,changed),boundCI=ci(raw['rival'],test))
        print(k,comp['top'],np.round([comp[n]for n in ('rival','boundary','winner','color','order','differential')],4))
        report[k]=comp
    report['contrast']={a:{name:ci((1 if name=='rival'else -1)*(v-allerrors[a][name]),test)for name,v in allerrors['hs19'].items()}for a in ('prior','lex')}
    report['baselines']=dict(refRMS=float(np.sqrt(summary(err(obsOrder-ref),test))),seqZero=float(np.sqrt(summary(err(obsOrder),test))),zero=float(np.sqrt(summary(err(impacts),test))))
    print(report['baselines'],report['hs19']['harm'],report['hs19']['seqHarm'])
    write(B/'forecast.json',report)
if __name__=='__main__':metrics()
