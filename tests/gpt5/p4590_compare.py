from p4590_base import *
N=len(test)
sl=np.arange(1,N*4,2)
def cent(x):return x-x.mean(-1,keepdims=True)
def gain(x,weights):
    all0=weights@np.asarray(x).T
    best=all0[:,:-1].min(1)
    return dict(best=int(all0[0,:-1].argmin()),vsBest=ci(1-all0[:,-1]/best),vsFirst=ci(1-all0[:,-1]/all0[:,0]),error=all0[0].tolist())
def compare():
    d=verify90('path1');panel=jsonread(D/'panel.json');atlas=jsonread(D/'atlas.json')
    check(D/'atlas.json',panel['atlas']);seal=jsonread(D/'seal.json');check(D/'pred.npz',seal['pred']);check(Path(__file__).with_name('p4590_seal.py'),seal['code']);check(D/'formula.md',seal['formula'])
    y=np.load(d/'scores.npz');p=np.load(D/'pred.npz')
    z=y['full'].reshape(-1,2,2,11);pick=z.argmax(-1)
    held=panel['test']
    out={};genmap=atlas['genera'];subgroups=defaultdict(list);table=[]
    for i,t in enumerate(held):
        g=t['genus'];a=atlas['loo'][t['id']];q=genmap[g]['excluded']
        if a['n']>=3 and a['model']!=None and a['truth']!=None:
            labels=[a['model'],a['truth'],atlas['globalPref'][g]]
            hits=[float((pick[i]==j).mean())for j in labels]
            subgroups['primary'].append((i,hits))
            if a['model']!=a['truth']:subgroups['conflict'].append((i,hits))
            if a['strict']and a['catStrict']:subgroups['strict'].append((i,hits))
            if None not in a['forms']:subgroups['form'].append((i,hits+[float((pick[i]==np.array(a['forms'])[:,None]).mean())]))
        if t['id']in {s for group in doc['triples']for s in group} and q['n']>=3 and q['model']!=None and q['truth']!=None:
            subgroups['independent'].append((i,[float((pick[i]==j).mean())for j in [q['model'],q['truth'],atlas['globalPref'][g]]]))
        def hue(k):return HUES[k] if k is not None else ''
        table.append([t['id'],*t['names'],g,HUES[t['gold']],a['n'],hue(a['model']),hue(a['truth']),*map(hue,a.get('forms',[None]*2)),*[HUES[j]for j in pick[i].ravel()]])
    with (D/'preferences.csv').open('w',encoding='utf-8-sig',newline='')as file:
        w=csv.writer(file);w.writerow(['id','name','alias','genus','reference','peers','model','catalogMode','latinPrior','aliasPrior','latin0','latin1','alias0','alias1']);w.writerows(table)
    for key,group in subgroups.items():
        agg=defaultdict(list)
        for i,h in group:agg[held[i]['genus']].append(h)
        mat=np.array([np.mean(a,0)for a in agg.values()]);family=[k.split('|')[0]for k in agg];W0=weights9(family)
        out[key]=dict(count=len(group),genera=len(agg),families=len(set(family)),micro=np.mean([h for i,h in group],0).tolist(),macro=mat.mean(0).tolist(),vsTruth=ci(W0@(mat[:,0]-mat[:,1])),vsGlobal=ci(W0@(mat[:,0]-mat[:,2])))
        print(key,len(group),len(agg),np.round(mat.mean(0),4),np.round(out[key]['vsTruth'],4))
    wr=weights9(fam9)
    errors={};reports={};methods=['pos','tok','omit','balanced','cross']
    for k in ['sens','natural']:
        est=['zero','pos','tok','omit','balanced','avg','last','cross']
        target=cent((y['plus']-y['minus'])*10 if k=='sens'else y['full'])[sl]
        v=np.stack([((target-p[m+'_'+k])**2).reshape(N,-1).mean(1)for m in est])
        errors[k]=v;reports[k]=dict(**gain(v,wr),models=est)
    for l in layers:
        data=np.load(d/f'B{l}.npz');mask=data['valid'][sl]
        ix0=np.where(mask)[0]//2
        need(np.array_equal(mask,valid(doc['rows'][1][::2])),'grid')
        for key,target in [('V',data['v'][sl][mask]),('A',np.moveaxis(data['a'][sl],-1,1)[mask])]:
            k=key+str(l);target=target.reshape(len(target),-1)
            v=np.stack([np.bincount(ix0,weights=((target-p[m+'_'+k])**2).mean(1))/np.bincount(ix0)for m in methods])
            errors[k]=v;reports[k]=dict(**gain(v,wr),models=methods)
    for name in ['V','A']:
        v=np.mean([errors[name+str(l)]for l in layers],0)
        errors[name]=v;reports[name]=dict(**gain(v,wr),models=methods,vsOmit=ci(1-(wr@v[-1])/(wr@v[2])))
    for k,a in reports.items():print(k,a['models'][a['best']],np.round(a['vsBest'],4),round(a['vsFirst'][0],4))
    np.savez(D/'loss.npz',**errors);save(D/'preferences.json',out);save(D/'predict.json',reports)
if __name__=='__main__':compare()
