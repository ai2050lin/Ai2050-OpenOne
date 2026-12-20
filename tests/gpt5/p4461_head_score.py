"""Head output sufficiency in disjoint noun pairs. Errors compare to all-head clamp, not to a fitted predictor."""
from p4461_heads import np,D,c,u,src,read,need,f64,color,margin,rms,ARMS,LAYERS,cap
from p4461_score import estimate,targets

def score(q,sel,selection):
    need(q==read(D/'questions.json') and sel==read(D/'split.json') and selection==read(D/'selection.json'),'frozen')
    ix=np.array(sel['test'])
    raw={}
    score={}
    metrics={}
    details=[{k:v[k] for k in ('case_id','noun','role','order','form')} for v in q['cases']]
    for k in ARMS:
        with np.load(D/(k+'_logits.npz')) as f:
            raw[k]=f['raw'].astype(float)
            score[k]=f['scores']
        with np.load(D/(k+'_35.npz')) as f:
            need(np.array_equal(cap.to_bits(cap.as_float(f['up'])*cap.as_float(f['gate'])),f['product']),'z')
            z=f64(f['product'][:,-1])
        metrics[k]=dict(z=z,M=margin(raw[k],q),colors=targets(raw[k],q['design']['choices']))
        y=color(score[k],q)
        for i,v in enumerate(details):
            v[k+'_M']=float(metrics[k]['M'][i])
            v[k+'_z']=float(z[i])
            v[k+'_answer']=q['design']['colors'][y[i]] if y[i]>=0 else 'tie' if score[k][i,13]==score[k][i,14] else 'noncolour'
    with np.load(u.D/'base_logits.npz') as f,np.load(u.D/'base_35.npz') as z:
        need(np.array_equal(f['raw'][ix],raw['base']) and np.array_equal(f['scores'][ix],score['base'])
            and np.array_equal(f64(z['product'][ix,-1]),metrics['base']['z']),'replay')
    ranking=[]
    for k in 'PN':
        for rank,i in enumerate(selection['ranks'][k]):
            ranking.append(dict(kind=k,rank=rank+1,layer=23+i//40,head=i%40,rms=selection['scores'][k][i]))
    src.write_csv(D/'ranking.csv',ranking)
    trial=[]
    tokens=[]
    rng=np.random.default_rng(4461)
    counts=rng.multinomial(20,[.05]*20,2000)
    for i,name in enumerate(['old0','old1','A','B']):
        block=np.arange(160*i,160*(i+1)).reshape(20,2,2,2)
        for order in ['all','NP','PN']:
            sub=block if order=='all' else block[:,:,int(order=='PN')]
            for k in 'PN':
                j=np.array(sel[k])[sub]
                b=score['base']
                strict=(b[sub,13]>b[sub,14])&(b[j,13]>b[j,14])&(b[sub,11]!=b[j,11])
                for code in ARMS[1:]:
                    if code[0]!=k:continue
                    y=score[code]
                    valid=strict&(y[sub,13]>y[sub,14])
                    tokens.append(dict(frame=name,order=order,arm=code,n=int(strict.sum()),
                        donor=int((valid&(y[sub,11]==b[j,11])).sum()),retain=int((valid&(y[sub,11]==b[sub,11])).sum())))
                for key,base in metrics['base'].items():
                    d=(base[j]-base[sub]).reshape(20,-1)
                    effects={tag:(metrics[k+tag][key][sub]-base[sub]).reshape(20,-1) for tag in ['all','top','rest','other','one']}
                    full=effects['all']
                    v=estimate(full,effects['top'],counts)
                    eall=rms(d-full)/rms(d)
                    other=rms(effects['other']-full)/rms(full)
                    one=rms(effects['one']-full)/rms(full)
                    trial.append(dict(frame=name,order=order,kind=k,metric=key,natural=rms(d),total=rms(full),
                       all_error=eall,one=one,top=v['error'],rest=v['prefix_error'],other=other,
                       share=v['share'],lo=v['lo'],hi=v['hi'],worst=v['worst'],
                       coverage=bool(min(rms(d),rms(full))>=.25 and eall<=.5),
                       sufficient=bool(v['error']<=.5 and v['prefix_error']<=.5),
                       advantage=bool(v['error']<=.9*other)))
    src.write_csv(D/'tokens.csv',tokens)
    summary=[]
    for k in 'PN':
        rows=[v for v in trial if v['kind']==k and v['metric'] in ['M','z'] and v['order']=='all']
        need(len(rows)==8,'summary')
        summary.append(dict(kind=k,**{col:sum(v[col] for v in rows) for col in ('coverage','sufficient','advantage')},
                           joint=sum(v['coverage'] and v['sufficient'] and v['advantage'] for v in rows)))
    return dict(summary=summary),details,trial
