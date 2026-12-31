"""Source ledger and held functional specificity. Additional scene contrasts exploratory."""
import p4771_stats as st
st.setup()
from p4771_stats import *
def srcname(b):return 'embedding' if b==0 else 'B%d/%s'%((b-1)//2,'attn'if b%2 else 'mlp')
def main():
    release.mkdir(exist_ok=True,parents=True)
    parent=base/'p4770'
    D=np.load(parent/'directions.npy')[:,[6,0]]
    np.save(release/'directions.npy',D)
    assert abs(D[tok]-np.load(M/'part512.npz')['direct']).max()<1.e-5
    out=read(R/'conclusion.json')['byDomain'];nodes={};study={}
    for h,uid in enumerate(G8):
        nodes['B31/U'+str(uid)]=dict(unit=uid,sourceColumn=at[h],control=[3359,3024][h],logit=D[tok,h].tolist(),rank1=read(parent/'vocabulary.json')['units'][str(uid)]['high'][:6])
    for (b,k,peer),kind in zip(lock['heads'],['name','choice']):
        nodes[f'B{b}/H{k}']=dict(layer=b,head=k,peer=peer,arm=kind)
    with (release/'sources.csv').open('w',encoding='utf8',newline='')as sf,(release/'responses.csv').open('w',encoding='utf8',newline='')as rf,(release/'branches.csv').open('w',encoding='utf8',newline='')as bf:
        S=csv.writer(sf);T=csv.writer(rf);B=csv.writer(bf)
        S.writerow(['domain','task','side','unit','branch','source','mean','absoluteMean','sd'])
        T.writerow(['domain','task','side','unit','n','correct','gate','up','z','directTargetVsFoil','singleOff','offCorrect','singleFlips','upNegative','zNegative','highZ','lowZ'])
        B.writerow(['domain','task','side','unit','arm','deltaGate','deltaUp','deltaZ','meanAbsDeltaZ','deltaGateTerm','deltaUpTerm','interaction','restoredZError'])
        for dom in types:
            focus=1 if dom=='transport'else 0
            study[dom]={}
            for name in ['neutral','quote','choice','context','alternate']:
                mask=(domain==dom)&(task==name)
                entry=study[dom][name]=dict()
                for c in ([0,1]if name in ['neutral','quote','choice']else[0]):
                    i=ix[mask&(side==c)];entry[str(c)]={}
                    for h,uid in enumerate(G8):
                        w=j('u'+str(uid));p=z[i,0,h]
                        direct=p*(D[tok[ti[i]],h]-D[tok[fo[i]],h])/a['rms'][i,0]if name in ['neutral','quote','choice']else None
                        T.writerow([dom,name,c,uid,len(i),ok[i,0].sum(),g[i,0,h].mean(),u[i,0,h].mean(),p.mean(),''if direct is None else direct.mean(),d[i,w].mean(),ok[i,w].sum(),(win[i,w]!=win[i,0]).sum(),(u[i,0,h]<0).sum(),(p<0).sum(),i[p.argmax()]+512,i[p.argmin()]+512])
                        srcs=entry[str(c)][str(uid)]={}
                        for b,key in enumerate(['gate','up']):
                            mat=pr[i,:,h+2*b];mu=mat.mean(0);amp=abs(mat).mean(0)
                            srcs[key]=[[srcname(q),float(mu[q])]for q in np.argsort(-amp)[:6]]
                            for q in range(64):S.writerow([dom,name,c,uid,key,srcname(q),mu[q],amp[q],mat[:,q].std()])
                        for lab in ['name','namePeer','choice','choicePeer','both']:
                            q=j(lab);delta=z[i,q,h]-p
                            silu=lambda x:x/(1+np.exp(-x))
                            G=silu(g[i,0,h]);dg=silu(g[i,q,h])-G;du=u[i,q,h]-u[i,0,h]
                            terms=[dg*u[i,0,h],G*du,dg*du]
                            err=abs(delta-sum(terms)).max();assert err<.001
                            B.writerow([dom,name,c,uid,lab,(g[i,q,h]-g[i,0,h]).mean(),du.mean(),delta.mean(),abs(delta).mean(),*[v.mean()for v in terms],err])
                if name in ['neutral','quote','choice']:
                    i=ix[mask&(side==0)];k=ix[mask&(side==1)]
                    assert np.array_equal(pair[i],pair[k])and np.array_equal(rev[i],rev[k])
                    def contrast(x):
                        xx=np.zeros(len(ix));xx[i]=x[i]-x[k];return ci(xx,i)
                    entry['scene']=dict()
                    for h,uid in enumerate(G8):
                        cs=entry['scene'][str(uid)]={}
                        for key,mat in [('gate',g),('up',u),('z',z)]:
                            cs[key]=contrast(mat[:,0,h])
                        for key in ['gate','up']:
                            mat=pr[:,:,h+(key=='up')*2]
                            delta=(mat[i]-mat[k]).mean(0)
                            cs[key+'Sources']=[[srcname(q),float(delta[q])]for q in np.argsort(-abs(delta))[:8]]
    with (release/'heads.csv').open('w',encoding='utf8',newline='')as fp:
        w=csv.writer(fp);w.writerow(['block','head','source','meanProjection','meanNorm','meanMass'])
        for l,H in enumerate(np.load(M/'part0.npz')['heads']):
            for h in range(32):
                for k,name in enumerate(['sentence','word']):w.writerow([l,h,name,*H[k,:,h]])
    write(release/'llama.json',dict(run=run,schema='native-1.9',snapshot=read(parent/'llama.json')['snapshot'],parent=dict(path='../p4770/llama.json',sha=sha(parent/'llama.json')),nodes=nodes,words=voc,arms=arms,
        evidence={k:sha(R/k)for k in ['case_results.jsonl','conclusion.json','main/done.json','main/lock.json','verified.json','seal.json','protocol.md']},sources=study,causal={dom:o['paths']for dom,o in out.items()}))
if __name__=='__main__':main()
