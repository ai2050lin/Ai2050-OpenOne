"""Group-resampled predictive and causal readouts. No fitting on P4710 outcomes."""
import json
from p4709_score import ratio
from p4710_predict import *
def ci(x,y=None):
    x=np.asarray(x,dtype=float)
    if y is None:y=np.ones(len(x))
    ix=np.random.default_rng(4710).integers(len(x),size=(4000,len(x)))
    draws=x[ix].sum(1)/y[ix].sum(1)
    return [float(x.sum()/y.sum()),*np.quantile(draws,[.025,.975]).tolist()]
def load(tag):
    f=R/tag[0]
    doc=read(R/(tag+'.json'))
    z=dict(np.load(f/'raw.npz'))
    return doc,center(z['natural']),z['cal'].reshape(36,3,2,11),*[dict(np.load(f/(key+'.npz')))for key in ('initial','condition','arms')]
def sse(x):
    return np.square(center(x)).reshape(36,-1).sum(1)
def compare(a,b,ref):
    return ci(b-a,ref)
def first(y,pred,tag):
    y=center(y)
    C,D=split(y);avg=training(tag).mean(0)
    ref=dict(C=sse(C-avg),D=sse(D),joint=sse(y-avg))
    out={};err={}
    rank=np.argsort(-y,axis=-1)
    low=np.diff(np.sort(y)[:,-2:])[:,0]<=1
    for key,h in pred.items():
        c,d=split(h)
        err[key]=dict(C=sse(c-C),D=sse(d-D),joint=sse(h-y))
        p=np.argsort(-h,axis=-1)
        hit=p[:,0]==rank[:,0]
        pos=np.arange(len(y))
        out[key]=dict(n=len(y),correct=int(hit.sum()),pair=int((np.sort(p[:,:2])==np.sort(rank[:,:2])).all(1).sum()),
                      low=int(low.sum()),lowHit=int(hit[low].sum()),rmse=float(np.sqrt(.2*err[key]['joint'].sum()/len(y))),
                      leadMAE=float(np.abs((y-h)[pos,rank[:,0]]-(y-h)[pos,rank[:,1]]).mean()),
                      **{k:compare(err[key][k],ref[k],ref[k])for k in ref})
    out['gain']={name:{k:compare(err['pair14'][k],err[name][k],ref[k])for k in ref}for name in ('pair0','plain14','lex14','tail14','pair8')}
    return out
def event(obs,pred,hit):
    n=int(obs.sum());m=int(pred.sum());tp=int((obs&pred).sum())
    g=int(obs.reshape(len(obs),36,-1).any((0,2)).sum())
    return dict(tp=tp,fp=m-tp,fn=n-tp,groups=g,n=n,exact=int((obs&pred&hit).sum()),precision=ratio(tp,m),recall=ratio(tp,n),f1=ratio(2*tp,n+m),usable=n>=20 and g>=10 and 2*tp>=max(n,m))
def dose(y,base,fit,pbase):
    y=center(y)
    top=np.argsort(-base)[:,:2];est=np.argsort(-pbase)[:,:2]
    low=np.diff(np.sort(base)[:,-2:])[:,0]<=1
    win=y.argmax(-1);change=win!=top[:,0]
    third=change&(win!=top[:,1])
    err={k:sse((v-y).transpose(1,0,2))for k,v in fit.items()}
    ref=err['flat'];out={}
    for k,v in fit.items():
        p=v.argmax(-1);a=p!=est[:,0];h=p==win
        out[k]=dict(n=int(h.size),hit=int(h.sum()),low=int(len(y)*low.sum()),lowHit=int(h[:,low].sum()),
            flip=event(change,a,h),third=event(third,a&(p!=est[:,1]),h),lowFlip=event(change&low,a&low,h),
            rmse=float(np.sqrt(.2*err[k].sum()/h.size)),R=compare(err[k],ref,ref),
            overLinear=compare(err[k],err['linear'],ref),overCommon=compare(err[k],err['common'],ref))
    return out
def score(tag):
    doc,y,cal,pred,cond,arms=load(tag)
    obs=np.stack([arms[str(i)]for i in range(len(doses))])
    init={}
    for label,ix in dict(main=np.arange(576),object=np.where(np.arange(576)//4%4==2)[0],
            oldverb=np.arange(576,720),oldlex=np.arange(720,864),oldname=np.arange(864,1008)).items():
        init[label]=first(y[ix],{k:h[ix]for k,h in pred.items()if not k.startswith('blind')},tag)
    report={}
    for method,fore,b in [('blind',{k[6:]:v for k,v in pred.items()if k.startswith('blind')},pred['pair14'][:576]),('natural',cond,y[:576])]:
        report[method]={}
        for name,ids in [('positive',[i for i,q in enumerate(doses)if min(q)>=0]),('negative',[6,7]),('middle',[3,4,5,8,9,10,11]),('corner',[0,1,2])]:
            report[method][name]=dose(obs[ids],y[:576],{k:z[ids]for k,z in fore.items()},b)
    write(R/f'{tag}_metrics.json',dict(init=init,dose=report))
    print(tag,'C D joint hit pair')
    for key,z in init['main'].items():
        if key!='gain':print(key,*[round(z[k][0],3)for k in ('C','D','joint')],z['correct'],z['pair'])
    for key,x in report.items():
        print(key,'R, overLinear, hit, flip f1, third f1')
        for label,f in x.items():
            z=f['type'];print(label,round(z['R'][0],4),np.round(z['overLinear'],4),z['hit'],z['n'],round(z['flip']['f1']or 0,3),round(z['third']['f1']or 0,3))
    with (R/f'{tag}_cases.jsonl').open('w',encoding='utf8')as f:
        for i,r in enumerate(doc['rows']):
            x=dict(row=i,pair=i^1,text=r['text'],natural=colors[y[i].argmax()],initial=colors[pred['pair14'][i].argmax()],
                dose=[[a,b,colors[obs[j,i].argmax()],colors[cond['type'][j,i].argmax()],colors[pred['blind_type'][j,i].argmax()]]for j,(a,b)in enumerate(doses)])
            f.write(json.dumps(x,ensure_ascii=False)+'\n')
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:score(tag)
