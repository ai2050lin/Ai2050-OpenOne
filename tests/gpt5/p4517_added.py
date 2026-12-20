"""Post hoc. Does the pair add new output predictions to a calibrated full readout?"""
from p4517_early import *
ADD17=BASE17/'added'
def nested17(x,y,group):
    # x and y have shape [species,layout,color]. Accumulate per-family sufficient stats.
    f,ix=np.unique([k[0] for k,g in group],return_inverse=True)
    stack=np.stack(x+[y],-1)
    moments=np.zeros((len(f),len(x)+1,len(x)+1),float)
    for j,(k,g) in enumerate(group):
        h=stack[g].reshape(-1,len(x)+1);moments[ix[j]]+=h.T@h/len(h)
    draws=draw14(f)
    # For each family evaluate mean loss after recalibrating on all *other* families.
    slopes=[];sse=[]
    for b in range(0,len(draws),100):
        w=draws[b:b+100]
        val=(w@moments.reshape(len(f),-1)).reshape(len(w),1,len(x)+1,len(x)+1)
        obs=w[:,:,None,None]*moments
        other=val-obs
        gram=other[:,:,:-1,:-1].copy()
        diag=np.arange(len(x));gram[:,:,diag,diag]*=1.000001
        gram[:,:,diag,diag]+=1e-14
        beta=np.linalg.solve(gram,other[:,:,:-1,-1:])
        z=np.concatenate([beta,-np.ones((*beta.shape[:2],1,1))],2)
        sse.extend((z.transpose(0,1,3,2)@obs@z)[:,:,0,0].sum(1)/val[:,0,-1,-1])
        if b==0:slopes=beta[0,:,:,0].mean(0).tolist()
    return 1-np.array(sse),slopes
def added17(q,log):
    m,z,full,base,_,lens=layout17();p=read(D17/'questions.json');ids={x['j']:i for i,x in enumerate(p)}
    new=full[:,0][:,[1,4]];old=base[:,0];h=np.vectorize(ids.get)(new);k=np.vectorize(ids.get)(old)
    with np.load(TR17/'local'/'projection.npz')as f:
        G=f['gamma'];raw=f['raw'];norm=f['norms']
    final=zero16(z[:,:11].astype(float));g=bygen17(m)
    multi=[j for j,v in enumerate(m['a'])if ' ' in v['common']];g2=bygen17(m,multi)
    lengths=[len(p[j]['spans']['N'])for j in h[:,0]]
    peer=[min((r for r,v in enumerate(m['a'])if r!=j and v['genus']==m['a'][j]['genus']),key=lambda r:(abs(lengths[j]-lengths[r]),m['a'][r]['code'])) for j in range(len(h))]
    rows=[];summary=[]
    for j,(label,layers) in enumerate([('hs20_27',np.arange(20,28)),('hs28_32',np.arange(28,33)),('hs34',np.array([34]))]):
        u=raw[2*layers]*norm[2*layers,:,None,None];g0=u[:,:,0];r=(g0*expit(g0)*u[:,:,1]).mean(0)
        dz=(r[h]-r[k])[:,::-1]
        a=lens[layers,:,3].mean(0,dtype=float)
        x=zero16((a[new]-a[old])[:,::-1])
        pair=dz[:,:,:2]@G[:2]
        # Same dimension and estimation budget. Compare to changing the weights of white/yellow in the existing readout.
        keep=np.zeros(11);keep[-2:]=1
        checks=dict(pair=pair,wrong=pair[peer],control=dz[:,:,2:4]@G[2:4],color=zero16(x*keep))
        for scope,idx,group in [('taxon',0,g),('common',1,g2)]:
            t=final[full[:,idx][:,[1,4]]]-final[base[:,idx]]
            data={'lens':nested17([x],t,group)}
            for key,v in checks.items():data[key]=nested17([x,v],t,group)
            for key,(R,beta) in data.items():
                row=dict(scope=scope,window=label,method=key,slope1=beta[0],slope2=beta[1] if len(beta)>1 else '')
                for tag,vals in [('R',R),('vsLens',R-data['lens'][0]),('vsColor',R-data['color'][0]),('vsWrong',R-data['wrong'][0]),('vsControl',R-data['control'][0])]:
                    row[tag],row[tag+'Lo'],row[tag+'Hi']=ci17(vals)
                rows.append(row)
            r0=data['pair'][0]
            summary.append(dict(scope=scope,window=label,passed=bool(all((r0-v[0])[0]>.05 and ci17(r0-v[0])[1]>0 for name,v in data.items() if name!='pair'))))
        log(label,j+1,3)
    return dict(summary=summary),rows,summary
if __name__=='__main__':stage17(ADD17,added17,dict(goal='After P4517 pair-only underperformed the full lens, test joint prediction without replacing any previous gate. Use other-family least squares on lens alone or lens plus one feature. Tiny proportional ridge 1e-6 on each diagonal and 1e-14 absolute floor. Refit per family bootstrap draw. Both layouts together each observed by its opposite, at hs20..27,28..32,34. 616 scientific, 571 common. No intercept. No target features.',
   controls='One extra feature: two-unit result or same-shape wrong subject, old 8362+15391 pair, or allow extra weight on the same lens white and yellow channels alone (zero others before recentering). Descriptive signal if positive lower vs lens. For advancement require >.05 gain lower>0 vs every control and both registers. No blind claim. CPU 900s 256MiB.'),[E17,TR17],['p4517_early.py','p4517_trace.py','p4517_units.py','p4517_native.py','p4517_account.py','p4517_scores.py'])
