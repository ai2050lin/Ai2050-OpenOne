"""Exploratory map. Factorial contrasts are descriptive, not extra tests of mediation."""
from p4682_panel import *
from p4680_metrics import Group,endpoint

def parts(v):
    # Split the change under material permutation at fixed query and order.
    x=v.astype(float).reshape(-1,2,2,2,v.shape[-1])
    delta=(x[:,0]-x[:,1])*.5
    order=np.array([1,-1])[None,:,None,None]
    question=order.swapaxes(1,2)
    c=np.stack([(delta*f).mean((1,2)) for f in [1,order,question,order*question]],axis=1)
    en=(c*c).sum(-1)
    assert np.allclose(en.sum(-1),(delta**2).sum(-1).mean((1,2)))
    return c,en
def summarize(x):
    c,en=parts(x)
    total=en.sum()
    return dict(rms=float(np.sqrt(total/len(c))),fraction=(en.sum(0)/total).tolist() if total>1.e-12 else None)
def normsq(v):return np.sum(v.astype(float)**2,axis=-1)
def graph(tag):
    path=B/tag[0]
    train=B/(tag[0]+'t')
    last=np.load(path/'last.npy',mmap_mode='r')
    sites=np.load(path/'sites.npz')
    ids=np.load(path/'units.npy')
    dev=np.load(train/'sites.npz')
    report={}
    # Families 0-31 are different-colour, 32-43 same.
    with open(B/f'{tag}_units.csv','w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['layer','selected','control','activity','control_activity','training_rank_stat','control_rank_stat',
        'selected_rms_delta','control_rms_delta','assignment','assignment_order','assignment_role','triple','n'])
        for k in range(28,36):
            a=sites['swap'+str(k)][:512]-sites['nat'+str(k)][:512]
            b=sites['swapctl'+str(k)][:512]-sites['ctl'+str(k)][:512]
            c,_=parts(a)
            e=(c*c).mean(0)
            act=dev['activity'+str(k)]
            rating=dev['rating'+str(k)]
            for u in range(128):
                wr.writerow([k,*ids[k-28,:,u],*act[:,u],*rating[:,u],np.sqrt((a[:,u]**2).mean()),
                     np.sqrt((b[:,u]**2).mean()),*e[:,u],len(a)])
    for title,sl in [('different',slice(0,512)),('same',slice(512,None))]:
        item=dict(layers=[summarize(last[k,sl]) for k in range(41)])
        n=len(last[0,sl])//16
        g=Group(np.arange(n),np.ones(n,bool))
        comparison=[]
        for k in range(1,41):
            _,en=parts(last[k,sl])
            by=en.reshape(n,2,4)
            a=by.sum(1)
            detail=[]
            for ix in [a,by[:,0],by[:,1]]:
                den=ix.sum(1)
                detail.append(dict(order=g.stat(ix[:,1],den),role=g.stat(ix[:,2],den),
                                   difference=g.stat(ix[:,2]-ix[:,1],den),
                                   families=int((ix[:,2]>ix[:,1]).sum())))
            comparison.append(detail)
        item['crossover']=[next((k+1 for k in range(40) if all(z[j]['difference'][0]>0 for z in comparison[k:])),None) for j in range(3)]
        item['comparison']=comparison
        item['roles']={k:summarize((np.load(path/'x0.npy',mmap_mode='r')[:,2] if k==0 else sites['role'+str(k)])[sl]) for k in [0,8,20,28,36,40]}
        item['units']={k:summarize((sites['swap'+str(k)]-sites['nat'+str(k)])[sl]) for k in range(28,36)}
        report[title]=item
    paths=np.load(path/'path.npz')
    ix=np.arange(512)
    group=Group(ix//16,ix>=0)
    report['bridge']={}
    for k in range(9,41):
        target=last[k,ix^4]-last[k,ix]
        delta=paths['bridge'+str(k)][:512]-last[k,ix]
        energy=normsq(target)
        temp=summarize(delta)
        temp.update(align=group.stat((delta*target).sum(-1),energy),
                    reconstruction=group.stat(energy-normsq(delta-target),energy))
        report['bridge'][k]=temp
    # Trace Qwen/GLM choices row by row; no use of training labels to choose cases.
    rows=read(B/f'{tag}_test.json')
    src=np.array([r['source'] for r in rows])
    dst=np.array([r['goal'] for r in rows])
    arms=np.load(path/'arms.npz')
    ep={k:endpoint(v,src,dst) for k,v in arms.items()}
    def trace(i):
        return dict(row=i,text=rows[i]['text'],donor=rows[i^4]['text'],unitExample={k:[int(ids[k-28,0,0]),
            float(sites['nat'+str(k)][i,0]),float(sites['swap'+str(k)][i,0])] for k in range(28,36)},
            results={k:[colors[v['win'][i]],float(v['margin'][i])] for k,v in ep.items()})
    report['examples']=[trace(0)]
    good=(src!=dst)&(ep['base']['win']==src)&(ep['free']['win']==dst)
    hit=ep['bridge']['win']==dst
    for filter_ in [good&hit&(ep['cut']['win']!=dst)&(ep['ctrl']['win']==dst),
                   good&~hit,good&hit&(ep['keep']['win']==dst)]:
        who=np.flatnonzero(filter_)
        if len(who):report['examples'].append(trace(int(who[0])))
    report['disagreements']={key:dict(onlyReference=int(np.sum(good&hit&(ep[key]['win']!=dst))),
        onlyVariant=int(np.sum(good&~hit&(ep[key]['win']==dst)))) for key in ['cut','ctrl','keep','ctrlkeep','none']}
    write(B/f'{tag}_atlas.json',report)
    print(tag,'assignment x role',[(k, report['different']['layers'][k]['fraction']) for k in (8,20,28,40)])
if __name__=='__main__':
    for tag in sys.argv[1:] or models:graph(tag)
