"""P4456 full-panel scoring. No use of intervention results for feature or pair selection."""
from p4456_basis import (np,read,need,prev,f64,cap,color,margin,rms,paired_share,baseline,scaled,src)

def matched(rows,bh,baseM,white,caliper=.5):
    out=[]
    for cell in range(8):
        ix=[i for i in range(cell,len(rows),8) if bh[i]==white]
        pairs=sorted((float(abs(baseM[i]-baseM[j])),i,j) for i in ix for j in ix if i<j)
        used=set()
        for diff,i,j in pairs:
            if diff>caliper:break
            if i in used or j in used or rows[i]['noun']==rows[j]['noun']:continue
            need(all(rows[i][k]==rows[j][k] for k in ('order','form','role','phrase')),'cell alignment')
            used.update([i,j])
            out.append((i,j))
    return out

def paired_metrics(rows,pairs,y,x):
    if not pairs:return dict(n=0,passed=False)
    i,j=np.asarray(pairs).T
    real=y[i]-y[j]
    predicted=x[i]-x[j]
    n=len(set(rows[t]['noun'] for pair in pairs for t in pair))
    result=dict(n=len(i),names=n,rmse=rms(real-predicted),null=rms(real),
        ties=int((real==0).sum()),sign_correct=int((real*predicted>0).sum()))
    result['passed']=len(pairs)>=20 and n>=12 and result['null']>0 and result['rmse']<=.75*result['null']
    return result

def score(q,D,source,sel,arms,*,fresh=False):
    rows=q['cases']
    need(read(D/'questions.json')==q and len(rows)%8==0,'input identity')
    n=len(rows)
    history=baseline(source,n)
    with np.load(prev.D/'weights.npz') as f:
        axis=f['scale']*f['w']*f['gamma']
        coeff=f['a33']
    with np.load(source/'natural_b33.npz') as a:
        raw=a['product'][0]
        z=f64(raw)
        after=f64(a['output'][0])
        post33=f64(a['post'][0])
    with np.load(source/'natural_b34.npz') as a:
        original=f64(a['up'][0,:,9998])
        z34=f64(a['product'][0,:,9998])
        post34=f64(a['post'][0])
    parts=dict(through30=history[:,31],B31=history[:,32]-history[:,31],B32=history[:,33]-history[:,32],
        att33=post33@axis-history[:,33],mlp33=(after-post33)@axis,att34=(post34-after)@axis)
    parts['scale_round']=original-sum(parts.values())
    if fresh:
        for level in (31,32):
            with np.load(source/f'natural_b{level}.npz') as a:
                branch=f64(a['post'][0])@axis
                need(np.max(abs(f64(a['output'][0])@axis-history[:,level+1]))<1e-7,'upstream')
                parts['att'+str(level)]=branch-history[:,level]
                parts['mlp'+str(level)]=history[:,level+1]-branch
    indices=sel['indices']
    with np.load(D/'controls.npz') as f:
        weights=np.zeros((17408,5120),np.float32)
        weights[f['ids']]=f['columns']
        computed,doses=scaled(raw,weights,indices)
        for k,v in computed.items():need(np.array_equal(v,f['override_'+k]),'dose')
        for k,v in doses.items():need(np.allclose(v,f[k],rtol=1e-10,atol=1e-10),'energy')
        del weights
    ds={k:[float(np.min(v/doses['positive'])),float(np.max(v/doses['positive'])),float(np.linalg.norm(v)/np.linalg.norm(doses['positive']))] for k,v in doses.items()}
    outcome=dict(arms=arms,doses=ds,calibrated=min(sel['calibrated'])>=.9 and
        all(.98<=ds[k][0] and ds[k][1]<=1.02 for k in ['equal0','equal1']),frames={})
    half=sel['indices']['positive']
    yhat=z[:,half]@coeff[half]
    m,h,u,top,gate={},{},{},{},{}
    choice=q['design']['choices']
    ids=sum(choice,[])
    for k in arms:
        with np.load(D/(k+'.npz'),allow_pickle=False) as f:
            v=f['raw'].astype(float)
            a=f['scores']
            need(v.shape==(n,48) and a.shape==(n,16) and np.isfinite(a).all() and np.isfinite(v).all(),'scores')
            for j,ix in enumerate(choice):
                pooled=np.logaddexp.reduce(v[:,[ids.index(x) for x in ix]],axis=1)
                need(max(abs(pooled-a[:,j]))<1e-5,'grouped scores')
            need(np.all(a[:,13]>=v.max(1)) and np.all(a[:,13]>=a[:,14]),'top')
            for i,tok in enumerate(a[:,11]):
                if tok in ids:need(a[i,13]==v[i,ids.index(tok)],'first raw score')
            if k=='off':need(not f['product'].any(),'knockout')
            else:need(np.array_equal(cap.to_bits(cap.as_float(f['up'])*cap.as_float(f['gate'])),f['product']),'B34 product')
            if k=='sham' or (not fresh and k=='base'):
                with np.load((D if k=='sham' else source)/'base.npz') as ref:
                    need(all(np.array_equal(f[name],ref[name]) for name in f.files),'replayed data')
            u[k]=f64(f['up'])
            gate[k]=f64(f['gate'])
            m[k]=margin(v,q)
            h[k]=color(a,q)
            top[k]=np.where(a[:,13]>a[:,14],a[:,11],-1).astype(int)
    need(np.array_equal(original,u['base']) and np.array_equal(original,u['restore'])
       and np.array_equal(u['only'],u['positive']) and np.array_equal(gate['restore'],gate['positive'])
       and np.array_equal(gate['only'],gate['base']),'factor controls')
    if 'off' not in arms:
        with np.load(source/'off.npz') as f:off_delta=margin(f['raw'].astype(float),q)-m['base']
    else:off_delta=m['off']-m['base']
    coef=read(prev.D/'conclusion.json')['linear']
    off_est=coef[0]-coef[1]*z34
    white=q['design']['colors'].index('white')
    bh=h['base']
    pairs=matched(rows,bh,m['base'],white)
    outcome.update(white_pairs=paired_metrics(rows,pairs,original-u['positive'],yhat),
         white_9998=paired_metrics(rows,pairs,off_delta,off_est),pair_ids=[list(x) for x in pairs])
    for frame in [0,1]:
        ix=np.array([r['form']==frame for r in rows])
        share=lambda x:paired_share(original,x,frame)
        orig=m['base'][ix]
        diff=m['positive'][ix]-orig
        stats={}
        for k in arms:
            loss=ix&(bh>=0)&(h[k]!=bh)
            w=loss&(bh==white)
            stats[k]=dict(share=share(u[k]),du=rms((original-u[k])[ix]),dm=rms((m[k]-m['base'])[ix]),
               lost=int(loss.sum()),to_colour=int((loss&(h[k]>=0)).sum()),white_lost=int(w.sum()),
               ties=int((loss&(top[k]<0)).sum()),white_gained=int((ix&(bh!=white)&(h[k]==white)).sum()))
        max_ctrl=max(abs(stats[k]['share']) for k in ['match0','match1','equal0','equal1'])
        paired=stats['positive']['share']
        sr=rms(diff)
        res=rms(m['restore'][ix]-orig)
        only=rms(m['only'][ix]-m['positive'][ix])
        effects={}
        for quantity,x in [('u',u),('M',m)]:
            for tag,first,other,both in [('halves','odd','even','positive'),('counter','positive','negative','joint')]:
                delta=x[both]-x[first]-x[other]+x['base']
                effects[quantity+'_'+tag]=rms(delta[ix])
        outcome['frames'][str(frame)]=dict(arms=stats,components={k:share(original-v) for k,v in parts.items()},
            predicted_share=share(original-yhat),max_control=max_ctrl,
            passed_u=outcome['calibrated'] and paired>=.15 and paired>max_ctrl+.05,
            passed_M=sr>=.25 and max(res,only)<=sr*.50,restore=res,only_error=only,
            direct_error=rms((original-u['positive']-yhat)[ix]),interaction=effects,
            strict=int((ix&(bh>=0)).sum()),white=int((ix&(bh==white)).sum()))
    outcome['passed']=all(a['passed_u'] and a['passed_M'] for a in outcome['frames'].values())
    table=[]
    for i,r in enumerate(rows):
        row={k:r[k] for k in ['case_id','noun','item','form','order','role','phrase']}
        row.update(z9998=z34[i],expected_loss_u=yhat[i],off_M_change=off_delta[i],off_M_predicted=off_est[i],
             **{k:v[i] for k,v in parts.items()})
        for k in arms:
            j=h[k][i]
            row[k+'_answer']=q['design']['colors'][j] if j>=0 else 'tie' if top[k][i]<0 else 'noncolour'
            row[k+'_M']=m[k][i]
            row[k+'_u']=u[k][i]
        table.append(row)
    paired=[]
    for i,j in pairs:
        paired.append(dict(first=rows[i]['case_id'],second=rows[j]['case_id'],A=rows[i]['noun'],B=rows[j]['noun'],
            M_A=m['base'][i],M_B=m['base'][j],actual_delta_u=(original[i]-u['positive'][i])-(original[j]-u['positive'][j]),
            predicted_delta_u=yhat[i]-yhat[j],actual_delta_M=off_delta[i]-off_delta[j],predicted_delta_M=off_est[i]-off_est[j]))
    return outcome,table,paired
