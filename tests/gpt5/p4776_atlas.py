"""Native-index atlas; common signed accounting in residual space."""
from p4776_stats import *
import p4776_stats as st
names=['+'.join(k for q,k in enumerate(['position','letter','role','answer'])if mask>>q&1)or 'mean'for mask in range(16)]
def csvout(name,cols,items):
    with (release/name).open('w',encoding='utf8',newline='')as f:
        w=csv.writer(f);w.writerow(cols);w.writerows(items)
def walsh(x):
    a=x.reshape(-1,8,3,2,x.shape[-1]).transpose(0,1,3,2,4).reshape(-1,16,3,x.shape[-1])
    return np.einsum('fc,bcte->bf te',np.asarray(doc['signs'],np.float32),a,optimize=True)/16
def frac(x,y):
    return float((x*y).sum()/(y*y).sum())
def cos(x,y):
    return float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()))
def atlas():
    assert (M/'done.json').exists()
    st.setup();L=st.L;j=st.j
    check_write(R,1<<30);release.mkdir(exist_ok=True)
    fc=[];native=[];trace=[];route=[];subset=[];down=[];allz={};fo=[];examples=[]
    pack=np.load(M/'part0.npz')
    h=st.join('hs14');end=st.join('hs21');y=walsh(end)
    series=[('hs14','in',walsh(h))]
    for l in range(14,21):
        a0=st.join(str(l)+'natural',1)
        for side,x in zip(['attention','mlp'],a0):
            h+=x;series.append((l,side,walsh(x)))
        assert np.isfinite(h).all()
        stage=walsh(h)
        for t in range(3):
            odd=[n for n in range(16)if n.bit_count()%2];energy=(stage[:,odd,t]**2).sum()
            for c in odd:
                route.append([l,forms[t],names[c],float((stage[:,c,t]**2).sum()/energy),frac(stage[:,c,t],y[:,c,t])])
        dr=st.join(str(l)+'drift',1)
        for f in forms:
            i=a[mode==f]
            for k,op in enumerate(st.arms):
                if op=='state21':continue
                trace.append([l,f,op,float(dr[k,i,1].sum()/dr[k,i,2].sum()),float(dr[k,i,0].mean())])
        for kind in ['H','M']:
            p=str(l)+kind
            which,ctrl=L[str(l)][kind]
            for field in ['norm','pair','effects','cross']:
                allz[p+field]=np.stack([f[p+field]for f in st.files]).mean(0)
            eff=allz[p+'effects'];pair=allz[p+'pair'];dis=pack[p+'cross']
            for col in which+ctrl:
                status='target'if col in which else'peer'
                share=pair[3,col]/np.sqrt(max(1.e-20,pair[0,col]*pair[1,col]))
                native.append([l,kind,col,status,dis[col],pair[3,col],share,allz[p+'norm'][col]])
                for t,form in enumerate(forms):
                    odds=eff[odd,t,col];v=odds.sum().clip(1.e-20)
                    fc.append([l,kind,col,status,form,v,*list(odds/v)])
            for t,form in enumerate(forms):
                for status,idx in [('target',which),('peer',ctrl),('all',range(eff.shape[-1]))]:
                    vec=eff[odd,t][:,idx].sum(1)
                    subset.append([l,kind,status,form,*list(vec/vec.sum().clip(1.e-20))])
    err=float(abs(h-end).max());assert err<.001,err
    for form,t in zip(forms,range(3)):
        for c in odd:
            ref=y[:,c,t]
            q=[frac(x[:,c,t],ref)for _,_,x in series]
            assert abs(sum(q)-1)<.002
            for (l,side,x),value in zip(series,q):
                fo.append([form,names[c],l,side,value,float((x[:,c,t]**2).sum()/(ref**2).sum())])
        i=a[mode==form]
        for key in ['edge21','edge28','gate','up','z']:
            v=st.join(key,1)
            for k,op in enumerate(st.arms):
                x=v[k]-v[0];d=v[0,a^1]-v[0]
                if key.startswith('edge'):
                    down.append([form,op,key,'all',frac(x[i],d[i]),float(np.linalg.norm(x[i],axis=1).mean())])
                else:
                    for c,uid in enumerate(anchor):
                        down.append([form,op,key,uid,frac(x[i,c],d[i,c]),float(abs(x[i,c]).mean())])
    for i,r in enumerate(rr):
        examples.append([i+384,r['mode'],r['rolepair'],r['cue'],r['pos'],r['label'],r['role'],r['answer'],*[int(st.win[i,j(op)])for op in ['clean','offH','offM','offHM','reverseHM','other','state14','state14Other','state21']]])
    csvout('writers.csv',['block','type','index','kind','discoveryCross','heldCross','heldCos','meanBatchRMS'],native)
    csvout('factors.csv',['block','type','index','kind','mode','oddEnergy']+[names[q]for q in odd],fc)
    csvout('groups.csv',['block','type','kind','mode']+[names[q]for q in odd],subset)
    csvout('residual.csv',['block','mode','factor','oddEnergyShare','fractionOfFinal'],route)
    csvout('formation.csv',['mode','factor','block','branch','signedContribution','relativeEnergy'],fo)
    csvout('intervention.csv',['block','mode','arm','pooledProjection','meanNorm'],trace)
    csvout('downstream.csv',['mode','arm','component','unit','pooledProjection','meanAbsOrNorm'],down)
    csvout('decisions.csv',['row','mode','roles','cue','position','label','role','answer','clean','offH','offM','offHM','reverseHM','other','state14','state14Other','state21'],examples)
    np.savez(release/'native.npz',**allz)
    align={names[k]:[cos(y[:,k,0],y[:,k,t])for t in [1,2]] for k in odd}
    old=base/'p4775/llama.json'
    write(release/'llama.json',dict(schema='native-1.14',run=run,parent=dict(path='../p4775/llama.json',sha=sha(old)),model=doc['model'],position='final colon, step zero',
      factorOrder=names,align=align,closure=err,anchor=anchor,lock=L,evidence={k:sha(R/k)for k in ['verified.json','seal.json','main/lock.json','main/done.json','conclusion.json','case_results.jsonl']},results=read(R/'conclusion.json')['results']))
    print('residual maxerr',err,'cross-form cos',align)
if __name__=='__main__':atlas()
