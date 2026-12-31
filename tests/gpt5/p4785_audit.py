"""Read back all actual inputs, head deltas and individual neuron interventions."""
from p4785_predict import *
from p4784_audit import gram
def stream(kind):
    for p in sorted(C.glob(kind+'*.npz')):yield dict(np.load(p))
def checkscore(d):
    assert all(np.isfinite(v).all()for v in d.values())
    assert np.all(d['logits'][...,0]>=d['option'].max(-1)-.0001)
    for i,v in enumerate(vocab):
        a=d['ids'][...,0]==v
        assert np.allclose(d['logits'][...,0][a],d['option'][...,i][a],atol=.0001,rtol=0)
def check():
    for k in ['seal','forecast_seal','causal_seal']:checkseal(R/(k+'.json'))
    for k,v in read(C/'done.json').items():assert sha(C/k)==v
    nat=natural();checkscore(nat)
    plan=read(R/'selection.json');assert eligibility(nat,False)==plan
    e=collections.defaultdict(float);bad=set(plan['excluded']);arms=read(C/'arms.json')
    def err(k,x,y,tol=.001):
        v=float(abs(x-y).max());assert v<tol,(k,v)
        e[k]=max(e[k],v)
    err('reference',nat['ref'],nat['option'][np.array([i+j for i in range(0,len(rows),576)for j in (0,1)])],.03)
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    for i,r in enumerate(rows):
        seq=doc['seq'][i];assert seq==tk.encode(r['text']).ids
        assert seq[-1]==25 and words[idx[i]^1]==r['other']
        tags=np.array(doc['reg'][i]);labs=np.array(seq)[tags==6]
        assert (labs==vocab[idx[i]^topic[i]^np.array(r['series'])]).all()
        if i%18<6:
            assert rows[i+6]['answer']==r['answer']==rows[i+12]['answer']
            assert (np.array(seq)[tags==2+speaker[i]]==np.array(doc['seq'][i+12])[np.array(doc['reg'][i+12])==2+speaker[i]]).all()
    pred=dict(np.load(R/'prediction.npz'));G=gram(15,8)
    for kind,A in arms.items():
        seen=[];j=A.index
        for p in stream(kind):
            checkscore(p);ids=p['index'];n=len(ids);r=np.arange(n)
            seen+=ids.tolist()
            assert np.array_equal(ids[r^1],ids^1)
            if kind=='code':
                assert np.all(idx[ids[r^3]]==idx[ids])
                assert np.all(speaker[ids[r^2]]==speaker[ids])
                assert np.all(policy[ids[r^2]]!=policy[ids])
            for a in ['clean']+([]if kind=='distance'else ['true1','true8']):
                err('logits',p['option'][:,j(a)],nat['option'][ids],.03)
                bad.update(slot[ids[p['ids'][:,j(a),0]!=nat['ids'][ids,0]]].tolist())
            for k,b in p.items():
                if 'err'in k:err('head',b,0)
            err('norm',p['amp'][...,0],p['amp'][...,1])
            z=p['term8'][0].astype(float);u=np.roll(z,37,-1)
            mag=lambda y:np.sqrt(np.maximum(0,((y@G)*y).sum(-1,keepdims=True)))
            for h,a in enumerate(A):
                err('H8',p['change8'][h],-z if a=='off8'or a.startswith(('cut','lock')) else -u*mag(z)/np.maximum(mag(u),1e-12)if a=='rot8' else 0)
            if kind=='distance':continue
            err('preDown',p['z'],p['gate']/(1+np.exp(-p['gate']))*p['up'],.002)
            err('natural',p['z'][0],nat['z'][ids],.002)
            for h,a in enumerate(A):
                for tag in ('24','27'):
                    q,w=p['term'+tag];delta=0
                    for k,m in [('wrong',1),('swap',2),('same',3),('off',0)]:
                        if a in [k+tag,k+'Pair']:delta=q[r^m]-q if m else -q
                    if a.startswith('lock'):delta=q[r^int(a=='lockWrong')]-w
                    err('H'+tag,p['change'+tag][h],delta)
                post=p['z'][h].copy()
                if a.startswith('cut'):err('damage',post,p['z'][1],.002)
                if a=='zeroCtrl':post[:,8:]=0
                elif a.endswith(('1','8'))and a[:-1]in ('pred','zero','mean','true','wrong')or a.startswith('cut'):
                    w=1 if a.endswith('1')else 8
                    key=a[3:].lower()if a.startswith('cut')else a[:-1]
                    src={'pred':pred['h14'][ids],'mean':pred['mean'][ids],'true':p['z'][0],'zero':np.zeros_like(post),'wrong':pred['h14'][ids^1]}[key]
                    post[:,:w]=src[:,:w]
                err('applied',post,p['applied'][h],.002)
        assert seen==plan['blocks'][kind]
    d=dict(run=runID,excluded=sorted(map(int,bad)),error=dict(e),counts={k:len(y)for k,y in plan['blocks'].items()})
    write(R/'audit.json',d);print(d)
if __name__=='__main__':check()
