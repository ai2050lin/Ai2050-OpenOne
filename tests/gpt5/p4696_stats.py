"""Reconstruct the signed interactions. Bootstrap entire quartets, never individual edges."""
from p4694_mechanism import ci,ratio,dot,cosine,compare,assessment,win,gap,competition,error,measure
from p4696_predict import *
def load(tag):
    folder=B/tag[0]
    old.verify(B/'seal.json')
    if tag=='llama':old.verify(B/'llama_seal.json')
    for name,h in read(folder/'done.json').items():assert sha(folder/name)==h
    lock=read(folder/'lock.json')
    assert lock['source']==sha(training(tag)[2]) and lock['digest']==sha(folder/'forecast.npz')
    assert lock['code']==sha(ROOT/'tests/gpt5/p4696_predict.py')
    for l,h in lock['features'].items():assert sha(folder/f'f{l}.npy')==h
    log=(folder/'progress.log').read_text()
    assert log.index(' B13 ')<log.index(' locked ')<log.index(' B14 ')
    return read(B/f'{tag}.json'),dict(np.load(folder/'arms.npz')),dict(np.load(folder/'forecast.npz'))
def power(x):return np.sum(x**2,axis=-1)
def delta(a,b,y,g):
    return ratio(power(y-b)-power(y-a),power(y),g)
def window(doc,z):
    n=len(doc['rows'])
    idx=cells(n//4)
    g=np.arange(len(idx))//12
    first=(np.arange(len(idx))%12)<6
    y=contrast(center(z['dynamic']),idx)
    variants={k:contrast(center(z[k]),idx) for k in ['A','B','AB','C','AC','BC']}
    variants['abOutsideOff']=variants['AB']-variants['A']-variants['B']
    variants['abOutsideOn']=y-variants['AC']-variants['BC']+variants['C']
    d={}
    for key,x in variants.items():
        d[key]=compare(x,y,g)
        d[key]['frames']=[compare(x[m],y[m],g[m])['recovery']for m in (first,~first)]
    d['BvsA']=delta(variants['B'],variants['A'],y,g)
    d['contributionBvsA']=delta(variants['BC'],variants['AC'],y,g)
    for label,off in [('A','BC'),('B','AC')]:
        mask=variants[off][first]
        ref=y[first]
        ix=cells(n//8)
        good,bad=[contrast(center(z[key+label]),ix)for key in ['save','wrong']]
        f=g[first]
        d['rescue'+label]=dict(recovered=compare(good,ref,f)['recovery'],closed=compare(mask,ref,f)['recovery'],
          wrong=compare(bad,ref,f)['recovery'],vsClosed=delta(good,mask,ref,f),vsWrong=delta(good,bad,ref,f))
    return d
def dose_stats(z):
    out={}
    for k in ('A','B','AB'):
        f=center(z['dose'+k])
        # At each dose subtract the two receiver responses to the very same writes.
        u=f[:,0]-f[:,1]
        g=np.arange(len(u))//2
        odd=(u[:,6:]-u[:,4::-1])/2
        even=(u[:,6:]+u[:,4::-1])/2-u[:,5,None]
        pair=power(odd)+power(even)
        out[k]=[]
        for it,t in enumerate(doses[6:]):
            a=odd[:,it];b=even[:,it]
            slope=odd[:,0]*t/doses[6]
            curve=even[:,0]*(t/doses[6])**2
            one=power(a-slope)+power(b)
            two=power(a-slope)+power(b-curve)
            denom=pair[:,it]
            out[k].append(dict(t=t,odd=ci(abs(margins(a)).mean(1),g),
                 even=ci(abs(margins(b)).mean(1),g),frac=ratio(power(b),denom,g),
                 slopeCos=ci(cosine(a,slope),g),curveCos=ci(cosine(b,curve),g),
                 linear=ratio(denom-one,denom,g),quadratic=ratio(denom-two,denom,g),added=ratio(one-two,denom,g),
                 slopeError=ratio(power(a-slope),denom,g)))
    return out
def score(doc,z,p):
    i,j=np.array(doc['edges']).T
    y,u=center(z['base']),center(z['dynamic'])
    idx=cells(len(y)//4)
    ref=contrast(u,idx)
    groups=i[idx[:,0]]//8
    g=i//8
    d={}
    for key in ['joint','legacy']:
        d[key]=measure(ref,contrast(p[key],idx),groups)
    d['natural']={k:dict(mae=ci(error(y,p[k]),np.arange(len(y))//8),hit=int(sum(win(y)==win(p[k]))))for k in ['mean','h0','h4','h8','h14','natural']}
    weak=gap(y[j])<=1
    predicted=gap(p['donor'])<=1
    d['lowDetection']=[int(sum(v))//3 for v in (weak,weak&predicted,~weak&predicted)]
    for label,mask in [('all',i>=0),('low',weak),('high',gap(y[j])>3),('predicted',predicted)]:
        w=competition(win(y[i][mask]),win(y[j][mask]),win(u[mask]))
        data={'counts':w}
        for key in ['donor','add','legacy','joint']:
            ans=assessment(y[i],y[j],u,p['natural'][i],p['donor'],p[key],mask)
            ans['mae']=ci(error(u,p[key])[mask],g[mask])
            data[key]=ans
        d[label]=data
    return d
def main(tag):
    doc,z,p=load(tag)
    ans=dict(window=window(doc,z),dose=dose_stats(z),score=score(doc,z,p))
    write(B/f'{tag}_analysis.json',ans)
    report(tag,ans)
def report(tag,ans):
    print(tag)
    for k,d in ans['window'].items():
        print(k,np.round(d['recovery'],4)if 'recovery'in d else {a:np.round(v,4).tolist() for a,v in d.items()} if type(d)==dict else np.round(d,4))
    for k,v in ans['dose'].items():print(k,np.round([[r[q][0] for q in ['odd','even','frac','linear','quadratic','added']]for r in v],5))
    d=ans['score']
    print('joint',d['joint'])
    for k in ['all','low','high']:
        print(k,d[k]['counts'],[(m,*[d[k][m][t]for t in ['changes','strict','thirdTP','thirdFP','thirdExact']])for m in ['donor','add','legacy','joint']])
if __name__=='__main__':main(sys.argv[1])
