"""B31 native units, input-region attention writes and functional reversal controls."""
import p4772_stats as st
import sys
st.setup(*sys.argv[1:])
from p4772_stats import *
def main():
    release.mkdir(exist_ok=True,parents=True)
    ids=lock['units'];D=np.load(M/'part0.npz')['direct'][:,ids]
    stats=read(R/(stem+'conclusion.json'))['results'];rec={}
    if not stem:
        v=np.load(M/'part0.npz')
        with (release/'ranking.csv').open('w',encoding='utf8',newline='')as file:
            w=csv.writer(file);w.writerow(['unit','state','rural','music','min','discoveryNorm','role'])
            for h in np.argsort(-v['country'].min(0)):
                role='positive'if h in lock['pos']else 'matched'if h in lock['ctrl']else 'anchor'if h in G8 else ''
                w.writerow([h,*v['country'][:,h],v['country'][:,h].min(),v['norms'][h],role])
    with (release/(stem+'responses.csv')).open('w',encoding='utf8',newline='')as rf,(release/(stem+'routing.csv')).open('w',encoding='utf8',newline='')as pf:
        w=csv.writer(rf);w.writerow(['frame','domain','side','unit','naturalGate','naturalUp','z','nNegative','directMargin','dz23','dz30','dzJoint','highest','lowest'])
        p=csv.writer(pf);p.writerow(['frame','domain','side','block','head','region','meanMass','11873Gate','1978Gate','11873Up','1978Up'])
        for f in dict.fromkeys(frame):
            rec[f]={}
            for t in dict.fromkeys(dom[frame==f]):
                mask=(dom==t)&(frame==f);ii=idx[mask&(side==0)]
                info=rec[f][t]={}
                for lab in [0,1]:
                    i=idx[mask&(side==lab)];b=info[str(lab)]={}
                    for h,uid in enumerate(ids):
                        x=z[i,0,h];v=x*(D[left[i],h]-D[right[i],h])/a['rms'][i,0]
                        w.writerow([f,t,lab,uid,g[i,0,h].mean(),u[i,0,h].mean(),x.mean(),(x<0).sum(),v.mean(),
                           *[(z[i,j(k),h]-x).mean()for k in ['h23','h30','joint']],int(i[x.argmax()]+start),int(i[x.argmin()]+start)])
                        b[str(uid)]=dict(direct=float(v.mean()),meanZ=float(x.mean()))
                    for layer,h,peer in lock['heads']:
                        for n in (h,peer):
                            for k,label in enumerate(['colon','examples','sentence','suffix','focus','query']):
                                p.writerow([f,t,lab,layer,n,label,a['mass'+str(layer)][i,n,k].mean(),*(a['p'+str(layer)][i,n,k]/a['preRMS'][i]).mean(0)])
                    q=j('u11873');v=j('pos')
                    b['opposed']=int(((d[i,q]<0)&(d[i,v]>0)).sum())
                    b['posDamage']=int((ok[i,0]&~ok[i,v]).sum());b['posHelp']=int((~ok[i,0]&ok[i,v]).sum())
                    if stem:
                        r=j('singlePos');p0=j('singlePosCtl');r0=j('singleOpposed')
                        b['single']=dict(pos=ci(d[:,r],i),control=ci(d[:,r]-d[:,p0],i),negative=ci(d[:,q],i),
                             both=ci(d[:,r0],i),opposed=int(((d[i,q]<0)&(d[i,r]>0)).sum()),net=int(ok[i,j('returnBoth')].sum()-ok[i,j('bothSinglesExtra')].sum()))
                if stem:
                    v=d[:,j('singlePos')];info['posTermMinusTopic']=ci(v-v[idx^1],ii)
    parent=base/'p4771/llama.json'if not stem else release/'llama.json'
    nodes={f'B31/U{uid}':dict(unit=uid,column=h,weights=D[:,h].tolist(),role='target'if h<2 else 'positive'if h<10 else 'control')for h,uid in enumerate(ids)}
    nodes.update({f'B{layer}/H{h}':dict(layer=layer,head=h,peer=k)for layer,h,k in lock['heads']})
    write(release/(stem+'llama.json'),dict(run=run,schema='native-1.10',snapshot=read(parent)['snapshot'],parent=dict(sha=sha(parent),path='../p4771/llama.json'if not stem else 'llama.json'),
        nodes=nodes,words=voc,arms=arms,conditions=rec,mediation={f:{t:x['paths']for t,x in stats[f].items()}for f in rec},
        evidence={str(k.relative_to(R)):sha(k)for k in [R/(stem+p)for p in ['case_results.jsonl','conclusion.json','protocol.md','seal.json']]+[M/'lock.json',folder/'done.json',R/'verified.json']}))
if __name__=='__main__':main()
