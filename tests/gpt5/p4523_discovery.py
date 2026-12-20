"""Discovery-only cross-validation and biological-family precision planning."""
from p4523_base import *

def grams23(q,log):
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    need(len(tr)==163 and len(te)==453 and not set(m['a'][j]['family'] for j in tr)&set(m['a'][j]['family'] for j in te),'split')
    need(set(f[:,:,[1,4]].ravel()).isdisjoint(f[:,:,[0,2,3]].ravel()),'leak')
    fields={}
    F=np.load(F20/'local/panel.npz')
    for a,s in enumerate(SOURCES):
        r=h[:,a];b0=k[:,a]
        for i in range(len(r)):
            for u,l in enumerate((1,4)):
                q0=p[r[i,u]];anc=p[b0[i,u]]
                need(q0['j']==f[i,a,l] and q0['name']==m['a'][i][('taxon','common')[a]] and anc['name']==m['heads'][i][a],'name')
                need(max(q0['pos'][:2])<q0['pos'][3] and q0['form']==anc['form']==l,'visibility')
        words=[p[j]['name']for j in r[:,0]]
        tokens=[[p[i]['ids'][t]for t in p[i]['spans']['N']]for i in r[:,0]]
        def add(tag,v):
            v=np.asarray(v,dtype=float)
            if v.ndim==3:v=v.mean(1)
            fields[s+'_'+tag]=v@v.T
        add('length',[[len(w),len(t),len(w.split())]for w,t in zip(words,tokens)])
        for key,lists in [('tokens',tokens),('trigrams',[[('.'+w.lower()+'.')[j:j+n] for n in (2,3) for j in range(len(w)+3-n)]for w in words])]:
            dictionary={};rows=[];cols=[]
            for i,words0 in enumerate(lists):
                for t in words0:rows.append(i);cols.append(dictionary.setdefault(t,len(dictionary)))
            X=csr_matrix((np.ones(len(rows)),(rows,cols)))
            fields[s+'_'+key]=(X@X.T).toarray()
        for name in ['embedding','hs12','finalV']:add(name,F[name][r])
        source=zero16(z[f[:,a][:,[1,4]],:11].astype(float)).mean(1)
        fields[s+'_scoreVector']=source
        add('sourceScore',source)
        att=B17(np.load(D17/'b29.npz')['head']).reshape(len(p),40,128)
        for tag,H in [('heads',[14,10]),('headControl',book(L19)['normPair'])]:
            add(tag,att[:,H].reshape(len(p),-1)[r])
        log('features '+s,1+a*3,8)
        with np.load(D17/'b34.npz')as raw:
            gate=raw['gate'];up=raw['up'];prod=raw['z']
        def activation(ii):
            g=B17(gate[ii]);return g*expit(g)
        # Chunks avoid simultaneously expanding all full-name and truncated BF16 records.
        arrays={tag:np.empty((len(r),17408),np.float32) for tag in ('firstOrder','mixed','recombined','nativeZ','anchor')}
        err=den=interaction=0.
        for j in range(0,len(r),32):
            cut=slice(j,j+32);full=r[cut];short=b0[cut]
            x=activation(full);x0=activation(short)
            y=B17(up[full]);y0=B17(up[short])
            L=(x-x0)*y0+x0*(y-y0);I=(x-x0)*(y-y0)
            real=B17(prod[full]);old=B17(prod[short])
            delta=real-old
            err+=float(np.square(delta-L-I).sum(dtype=float));den+=float(np.square(delta).sum(dtype=float))
            interaction+=float(np.square(I).sum(dtype=float))
            for tag,v in zip(arrays,[L,I,L+I,real,old]):arrays[tag][cut]=v.mean(1)
        for tag,v in arrays.items():add(tag,v)
        add('anchorSum',arrays['anchor']+arrays['firstOrder'])
        fields[s+'_replay']=np.array([np.sqrt(err/den),interaction/den])
        need(np.sqrt(err/den)<.05,'native precision')
        del arrays,gate,up,prod
        log('native '+s,2+a*3,8)
    fields['train']=np.array(tr);fields['test']=np.array(te)
    return m,z,f,tr,te,fields

def discover23(q,log):
    m,z,f,tr,te,fields=grams23(q,log)
    rows=[];summary=[];chosen={}
    models=SIMPLE+CAND+('anchor',)
    families=sorted({m['a'][j]['family']for j in tr})
    for a,s in enumerate(SOURCES):
        K={name[len(s)+1:]:v for name,v in fields.items()if name.startswith(s+'_')}
        pred={name:np.full((len(tr),11),np.nan)for name in models}
        T=zero16(z[f[tr,1-a][:,[0,2,3]],:11].astype(float))
        target=np.full((616,3,11),np.nan);target[tr]=T
        for fam in families:
            fit=[i for i in tr if m['a'][i]['family']!=fam]
            hold=[i for i in tr if i not in fit]
            fold=fit23(m,K,target.mean(1),fit,hold,models)
            for t,Y in fold.items():pred[t][[tr.index(i)for i in hold]]=Y
        pairs,loss=errors23(m,tr,target,pred)
        R,info=points23(m,pairs,loss)
        need(np.isfinite(R).all(),'CV')
        best=lambda group:max(group,key=lambda n:R[0,models.index(n)])
        base=best(SIMPLE);candidate=best(CAND)
        gain=R[:,models.index(candidate)]-R[:,models.index(base)]
        # Cluster-bootstrap SE of discovery OOF gap; approximate precision, not confirmatory power.
        se=float(gain[1:].std(ddof=1))
        chosen[s]=dict(simple=base,candidate=candidate,cvGain=float(gain[0]),se=se,
            approximateMDE38=2.802*se*np.sqrt(len(families)/38),
            approximateFamiliesFor05=int(np.ceil(len(families)*(2.802*se/.05)**2)),
            relativeDeltaError=float(K['replay'][0]),interactionOverDelta=float(K['replay'][1]))
        for j,name in enumerate(models):
            row=dict(source=s,model=name,**info);ci21(row,'R',R[:,j]);summary.append(row)
        for key,sel in groups20(m,pairs):
            rows.append(dict(source=s,family=key[0],genus=key[1],n=len(sel),**dict(zip(('den',)+models,loss[sel].mean(0)))))
        fields[s+'_oof']=np.stack(list(pred.values()),-1)
        log('cross-validation '+s,7+a,8)
    archive20(D23,**fields)
    return dict(chosen=chosen,models=list(models),trainingFamilies=families,
        limitations='Approximate MDE from OOF whole-family resampling treats selection and training as fixed; unstable with few families. Mixed term energy divided by total is NOT a variance partition. Native z rounded BF16; decomposition computed in FP32. Anchor-only diagnostic excludes species epithet but may identify species via final common word.'),rows,summary

if __name__=='__main__':
    stage23(D23,discover23,'Leave one discovery family out at a time on 163 species. Loss is equal-genus pairwise SSE on each frame. Separate maximizers among prespecified simple and candidate methods. Est. two-sided 5%, 80% MDE from 4000 family resamples before evaluating. No target layout scored outside training at this stage. Store all kernels and OOF predictions.')
