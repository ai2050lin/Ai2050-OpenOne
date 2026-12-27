"""Object-level inference and within-template prediction checks."""
from p4686_predict import *
import csv

def interval(v):
    a=np.asarray(v,dtype=float)
    a=a.reshape(35,-1).mean(1)
    w=np.random.default_rng(4686).multinomial(35,np.ones(35)/35,10000)
    return [float(a.mean()),*np.quantile(w@a/35,[.0025,.9975,.025,.975]).tolist()]

def cosine(x,y):
    return (normalize(x) * normalize(y)).sum(-1)

def score(z,source,goal):
    i=np.arange(len(z))
    rival=z.astype(float)
    rival[i,goal]=-np.inf
    margin=z[i,goal]-rival.max(1)
    rival[i,source]=-np.inf
    third=rival.argmax(1)
    block=(z[i,goal]>z[i,source])&(margin<0)
    return dict(win=z.argmax(1),margin=margin,third=third,block=block)

def table(file,data):
    with file.open('w',encoding='utf-8-sig',newline='')as out:
        writer=csv.writer(out)
        writer.writerow(data.keys())
        writer.writerows(zip(*data.values(),strict=True))

def geometry(root,train,objects):
    result={}
    raw={}
    for k in levels:
        def difference(folder):
            h=np.load(folder/f'h{k}.npy').astype(float)
            e=np.load(folder/'h0.npy').astype(float)
            return ((h[1::2]-h[::2])-(e[1::2]-e[::2])).reshape(-1,4,4,h.shape[-1])
        x=difference(root)[objects]
        common=difference(train).mean(0)
        residual=x-common
        raw[k]=dict()
        for which,positions in [('joint',slice(None)),('first',0),('last',3)]:
            vec=x[:,:,positions].reshape(35,4,-1)
            remain=residual[:,:,positions].reshape(35,4,-1)
            shared=common[:,positions].reshape(4,-1)
            info=[]
            for f in range(4):
                sim=normalize(remain[:,0])@normalize(remain[:,f]).T
                selfsim=sim.diagonal()
                wrong=(sim.sum(1)-selfsim)/34
                gap=selfsim-wrong
                info.append(dict(raw=float(cosine(vec[:,0],vec[:,f]).mean()),
                    residual=float(selfsim.mean()),control=float(wrong.mean()),gap=interval(gap),
                    common=float(cosine(vec[:,f],shared[f:f+1]).mean()),
                    ratio=float(np.linalg.norm(remain[:,f])/np.linalg.norm(vec[:,f])),
                    retrieval=int((sim.argmax(1)==np.arange(35)).sum())))
                raw[k][which,f]=gap
            result[f'{k}_{which}']=info
    return result,interval(raw[20]['joint',1]-raw[8]['joint',1])

def centered(x):
    v=x.reshape(35,-1,x.shape[-1])
    return (v-v.mean(0)).reshape(x.shape)

def analyze(tag):
    root=B/tag[0]
    train=B/(tag[0]+'t')
    for folder in [train,root]:
        for name,digest in read(folder/'done.json').items():assert sha(folder/name)==digest
    doc=read(B/f'{tag}_test.json')
    ids=np.arange(len(doc))
    source=np.array([r['source']for r in doc])
    goal=np.array([r['goal']for r in doc])
    different=source!=goal
    objects=different[::8]
    assert int(objects.sum())==35
    frame=np.array([r['frame']for r in doc])
    scores={k:v.astype(float) for k,v in np.load(root/'arms.npz').items()}
    stats={k:score(z,source,goal)for k,z in scores.items()}
    base=stats['base']['win']
    correct=(base==source)
    pairs=correct[::2]&correct[1::2]
    fields={key:[r[key]for r in doc]for key in ['group','object','text','frame','role','source','goal']}
    fields.update(correct=correct,pair=pairs.repeat(2))
    report=dict(behavior={},dose={},tests={},prediction={})
    for key,mask in [('different',different),('same',~different)]:
        def counts(sel):
            return [int(sel.sum()),int(correct[sel].sum()),int(pairs[sel[::2]].sum()),
                    int(correct[sel&((ids%2)==0)].sum()),int(correct[sel&((ids%2)==1)].sum())]
        report['behavior'][key]=[counts(mask&(frame==j))for j in range(4)]+[counts(mask)]
    report['geometry'],report['tests']['geometry']=geometry(root,train,objects)
    for name,a in stats.items():
        fields[name+'Win']=a['win']
        fields[name+'Margin']=a['margin']
    for k in levels:
        def stage(key):return stats[f'{k}_{key}']
        def change(key):return stage(key)['margin']-stage('half')['margin']
        grid={}
        for label,names in dict(half=['half'],random=['random0','random1','random2'],wrong=['other0','other1'],
            raw=['raw'],common=['C'],individual=['individual'],E=['E'],full=['full']).items():
            magnitudes=np.array([abs(change(n)) for n in names]).mean(0)
            shifts=np.array([change(n)for n in names]).mean(0)
            w=np.array([stage(n)['win'] for n in names])
            shifted=(w!=stage('half')['win'])
            eligible=(~different)&correct
            grid[label]=dict(mae=interval(magnitudes[different]),mean=interval(shifts[different]),
                flipped=int(shifted[:,different].sum()),n=int(shifted[:,different].size),
                hit=int((w[:,different]==goal[different]).sum()),sameLoss=int((w[:,eligible]!=source[eligible]).sum()),
                sameN=int(w[:,eligible].size))
            fields[f'{k}_{label}Abs']=magnitudes
        mat=np.load(root/f'norms{k}.npz')
        grid['cosine']=np.mean([mat[key][different] for key in ['other0Cos','other1Cos']],axis=(0,1)).tolist()
        grid['Cgap']=interval((change('full')-change('C'))[different])
        grid['orthGap']=interval((fields[f'{k}_wrongAbs']-fields[f'{k}_randomAbs'])[different])
        report['dose'][k]=grid
    report['tests']['orth']=report['dose'][14]['orthGap']
    report['tests']['Cgap']=report['dose'][14]['Cgap']
    observed=outputs(scores,doc)
    pred=np.load(root/'forecast.npz')
    for mode in ['known','novel']:
        mask=different&((frame>=2)if mode=='novel'else True)
        result={}
        for col,k in enumerate(levels):
            y=observed[:,col]
            yy=centered(y[mask,:4])
            true=score(y[:,4:],source,goal)
            field=f'{mode}_{k}'
            fields[field+'Third']=true['third']
            fields[field+'Blocked']=true['block']
            per={}
            for feature in ['template',0,*levels]:
                x=pred[f'{mode}_{feature}'][:,col]
                xx=centered(x[mask,:4])
                forecast=score(x[:,4:],source,goal)
                err=abs(y[:,:4]-x[:,:4])
                third=forecast['third']==true['third']
                tagfield=field+'_'+str(feature)
                for j in range(4):
                    fields[tagfield+'y'+str(j)]=x[:,j]
                fields[tagfield+'Third']=forecast['third']
                fields[tagfield+'Block']=forecast['block']
                fields[tagfield+'MAE']=err.mean(1)
                per[feature]=dict(n=int(mask.sum()),mae=err[mask].mean(0).tolist(),mean=interval(err[mask]),
                    r2=(1-((yy-xx)**2).sum(0)/(yy**2).sum(0)).tolist(),
                    third=int(third[mask].sum()),winner=int((forecast['win'][mask]==true['win'][mask]).sum()),
                    actual=int(true['block'][mask].sum()),alarms=int(forecast['block'][mask].sum()),
                    detected=int((true['block']&forecast['block']&mask).sum()))
                if feature==8:
                    err8=err
                    third8=third.astype(float)
            result[k]=per
            if mode=='novel' and k==20:
                report['tests']['gain']=interval((err8-err)[mask])
                report['tests']['third']=interval((third.astype(float)-third8)[mask])
                report['joint']=all(per[20]['mean'][0]<per[j]['mean'][0] and per[20]['third']>per[j]['third'] for j in ['template',0])
        report['prediction'][mode]=result
    table(B/f'{tag}_atlas.csv',fields)
    write(B/f'{tag}_summary.json',report)
    print(tag,report['behavior'],report['tests'],report['joint'],flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:analyze(name)
