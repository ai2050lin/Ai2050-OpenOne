from p4592_third_seal import *

def analyze(y,base,m):
    wt=weights9(np.arange(24))
    perm=np.random.default_rng(4592).choice([-1.,1.],(100000,24))
    loss=lambda x:(x*x).reshape(24,-1).mean(1)
    out={};tests={}
    for k,v in m.items():
        a=base.argmax(-1)[:,None,None];b0=y.argmax(-1);c=v.argmax(-1)
        out[k]=dict(changed=int((a!=b0).sum()),recovered=int(((a!=b0)&(c==b0)).sum()),mislead=int(((a==b0)&(c!=b0)).sum()),correct=int((b0==c).sum()))
    for task,fn in [('total',lambda x:x),('inter',dc)]:
        errors={k:loss(fn(v-y)) for k,v in m.items()}
        for k in m:out[k][task]=float(errors[k].mean())
        for label,names in [('simple',['add','zero','form','col','copy']),('two',['two']),('one',['one'])]:
            baseline=np.stack([wt@errors[k]for k in names])
            diffs=np.stack([errors[k]-errors['low'] for k in names]).T
            p=(1+(np.abs(perm@diffs)>=np.abs(diffs.sum(0))-1e-10).sum(0))/100001
            tests[task+label]=dict(best=names[int(baseline[:,0].argmin())],gain=ci(1-(wt@errors['low'])/baseline.min(0)),p=float(p.max()))
    adj=0
    for i,k in enumerate(sorted(tests,key=lambda t:tests[t]['p'])):
        a=tests[k];a['holm']=adj=max(adj,min(1.,(6-i)*a['p']));a['pass']=a['gain'][1]>0 and adj<.05
    return dict(methods=out,tests=tests)

def score():
    guard();d=D/'thirdSeal.json';p=jsonread(d)
    check(d,jsonread(D/'last1/offline_plan.json')['design']['seal'])
    check(D/'thirdPred.npz',p['pred']);check(Path(__file__).with_name('p4592_third_seal.py'),p['code'])
    check(D/'third.md',p['protocol']);check(D/'third1/local/index.json',p['parent'])
    a,x=third_mat('third1');y,x2=third_mat('last1')
    need(np.max(abs(x-x2))<.0002 and np.isfinite(y[:,3:,3:]).all(),'grid')
    pred=dict(np.load(D/'thirdPred.npz'))
    pred2,detail=blind(a,x,cent(tables('dev')[0]))
    need(pred.keys()==pred2.keys() and all(np.max(abs(pred[k]-pred2[k]))<1.e-9 for k in pred) and np.array_equal(pred['form'],pred['form2']),'replay')
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    orig=jsonread(D/'panel.json')['rows'][156:]
    for j,r in enumerate(jsonread(D/'thirdPanel.json')['rows']):
        s=orig[6*(j//6)+(j+4)%6]
        need(tk.encode(r['text']).ids==r['ids'] and r['ids'][5:-7]==s['ids'][5:-7] and r['id']==s['id'],'text')
    last=jsonread(D/'rest1/local/index.json')['end'];stats={}
    for name in ['third1','last1']:
        d=D/name/'local';i=jsonread(d/'index.json');need(i['start']>last,'serial');last=i['end']
        if name=='last1':need(stamp<p['time']<i['start'],'seal')
        else:stamp=last
        q=np.load(d/'cases.npy');z=np.load(d/'scores.npz')
        need(np.all(q[:,5]==6*q[:,0]+q[:,1])and len(np.unique(q,axis=0))==len(q)==jsonread(d.parent/'offline_plan.json')['design']['cases'],'case count')
        sel=(q[:,3]==0)&(q[:,4]==0)
        replay=abs(z['full'][q[sel,5]]-z['y'][sel]).max();err=z['dose'][:,:,3].max()
        need(np.isfinite(z['dose']).all()and err<.001 and replay<.0002,'quality')
        stats[name]=dict(cases=len(q),RR=float(replay),dose=float(err),index=sha(d/'index.json'),start=i['start'],end=last)
    data=dict(verification=stats)
    for tag,sl in [('held',slice(48,None)),('dev',slice(0,48))]:
        data[tag]=analyze(y[sl,3:,3:],x[sl],{k:v[sl] for k,v in pred.items()})
        h=np.eye(3)-np.ones((3,3))/3
        for k in pred:
            e=(y[sl,3:,3:]-pred[k][sl]).transpose(0,3,1,2)
            need(abs(np.mean((h@e@h)**2)-data[tag]['methods'][k]['inter'])<1e-10,'inter')
    print(data['held'])
    print(data['dev']['tests'],stats)
    save(D/'thirdResults.json',data)
if __name__=='__main__':score()
