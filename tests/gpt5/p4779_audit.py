"""Independent checks of tokens, matched dose, algebra, assigned donors and raw replay."""
from p4779_panel import *
M=R/'main3'
import json, csv
run='P4779/'+sha(R/'seal.json')[:16]
rows=read(R/'rows.json');doc=read(R/'llama.json')
spec=read(M/'arms.json');arms=list(spec);j=arms.index
n=len(rows);a=np.arange(n)
slot,mode,topic,order,rank,mapping,demo,rolepair=[np.array([r[k]for r in rows])for k in ('slot','mode','topic','order','rank','mapping','demo','rolepair')]
idx=np.array([words.index(r['answer'])for r in rows]);tokens=np.array(doc['cols'])[:,0];lex=idx//2
def part(i):return M/f'part{i}.npz'
def dif(x,y,lim=.002):
    v=float(np.max(abs(x-y)))
    assert v<lim,v
    return v
def audit(start):
    p=np.load(part(start));ii=a[start:start+256];ll=np.arange(len(ii))
    for k in p.files:assert np.isfinite(p[k]).all(),k
    o=p['option'];assert np.all(p['logits'][:,:,0]>=o.max(-1)-.00001)
    for b in range(4):
        x,y=np.where(p['ids'][:,:,0]==tokens[b])
        if len(x):dif(p['logits'][x,y,0],o[x,y,b],.00001)
    bad=[]
    for h,key in enumerate(['clean','replay']):
        delta=np.where(p['ids'][:,h,0]!=p['orig_ids'][:,0])[0]
        assert np.array_equal(delta,p[key+'Bad']);bad.extend(ii[delta].tolist())
    replay=dif(o[:,:2],p['orig_option'][:,None],.03)
    g=p['gate'];u=p['up'];s=g/(1+np.exp(-g));z=p['before'];ap=p['applied']
    prod=dif(s*u,z);norm=dif(p['numer']/p['rms'],u)
    dif(z[0],p['18M'][:,0]);dif(p['enter24'][0],p['17H']);dif(p['z31'],p['gate31']/(1+np.exp(-p['gate31']))*p['up31'])
    for l in range(14,21):
        for k in 'HM':
            r,b,q=p[f'{l}{k}amp'].T
            assert np.allclose(r,b*q,atol=.001,rtol=.001)
    for h in ['24','27']:
        dif(p['enter'+h][0]@p['coef'+h],p['proj'+h])
    for k,op in spec.items():
        if 'xor'in op:
            b=ii^op['xor']
            assert np.all(slot[ii]==slot[b]) and np.all(lex[ii]==lex[b]) and np.all(order[ii]==order[b])
            if k!='replay':
                assert np.all(mode[b]!=mode[ii])
                assert np.all((topic[ii]^topic[b])==int(k[-2]))
                assert np.all((idx[ii]^idx[b])==int(k[-1]))
        h=j(k);expected=z[h]
        f=op.get('fix')
        if f=='G':expected=s[0]*u[h]
        if f=='U':expected=s[h]*u[0]
        if f=='GU':expected=p['18M'][:,0]
        if f in ['topic','wrong','order']:expected=p['18M'][ll^dict(topic=5,wrong=4,order=8)[f],0]
        if op.get('lo',99)<=18<=op.get('hi',-1):expected=p['18M'][ll^op['xor'],0]
        dif(ap[h],expected)
        if f:dif(z[h],z[j('off'+str(op['mask']))])
    equal=dif(abs(p['peerAfter'][j('fixequal')]-p['peerBefore'][j('fixequal')]),p['ratio']*abs(p['18M'][:,0]-z[j('off3')]),.001)
    dif(p['peerAfter'][j('fixequal')]-p['peerBefore'][j('fixequal')],p['peerBefore'][j('fixanti')]-p['peerAfter'][j('fixanti')])
    return dict(start=start,bad=sorted(set(bad)),replay=replay,product=prod,up=norm,match=equal)
def main():
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
    for f,h in read(M/'done.json').items():assert sha(M/f)==h
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    for i,r in enumerate(rows):
        assert r['row']==i and tk.encode(r['text']).ids==doc['seq'][i]
        assert r['key'][rank[i]^order[i]]==r['answer']
        assert (idx[i]^mapping[i])%2==topic[i]
        st=r['text'].split('\n')[-2].split(' | ')
        assert st[rank[i]]==r['answer']+' = '+['sports','weather'][topic[i]]
        assert rows[i^8]['answer']==r['answer'] and rows[i^8]['rank']!=r['rank']
    assert np.all((a//32)==slot)and np.all((a%2==0)==(np.array([x['pos']for x in rows])==0))
    checks=[audit(i)for i in range(0,n,256)]
    data=dict(checks=checks,excludedSlots=sorted({v//32 for b in checks for v in b['bad']}))
    print(data);write(R/'audit.json',data)
if __name__=='__main__':main()
