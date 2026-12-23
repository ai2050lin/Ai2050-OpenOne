"""Same-host consistency checks. Never assert independent replication from these."""
from p4589_score import *
def audit():
    td=D/'test1/local';fd=D/'follow1/local';p=validate(td)
    validate(fd)
    check(td/'index.json','b8317bb7e621457f2fa72001f6463f21f6de8d7ed5a7d12e8dc86665a2527f1f')
    check(TR/'index.json','4047a3ee2dfa0f7719f2f9d9956b47ed9a3d72dfab11dde082b55593bfe82f65')
    check(D/'pool.json',doc['pool']);check(D/'screen.md',doc['screen'])
    z=np.load(td/'scores.npz');u=np.load(fd/'scores.npz')
    alt=np.load(fd/'donors.npz');idx=alt['use'];orig=np.load(td/'donors.npz')['use']
    tr,te=doc['rows']
    need(not {r['family']for r in doc['train']}&set(fam9),'split')
    need(len(set(t['id']for t in test))==len(test),'distinct')
    need(all(len(r['ids'])==r['end']+7 and r['end']>r['start']for r in tr) and [r['id'] for r in tr if r['end']==r['start']+1]==['FIOB'],'training includes one unsplit alias')
    need(all(r['clean']and not set(r['token'][0])&set(r['token'][1])for r in test),'cue')
    need(all(len(r['ids'])==r['end']+7 and r['end']-r['start']>r['split']>0 for r in te),'test position')
    drift=[float(abs(x-y).max())for x,y in [(z['full'][orig],z['self']),(z['full'],u['full']),(u['full'][idx],u['self']),(u['mid'],z['cut'][np.searchsorted(orig,idx)])]]
    need(max(drift)<2e-4,'replay')
    for f in (td,TR):
        for l in layers:
            g=np.load(f/f'B{l}.npz');a=g['a']
            need(np.isfinite(g['v']).all()and np.isfinite(a).all()and (a>=0).all()and a.sum(-1).max()<1.0001,'attention')
            need((g['v'][~g['valid']]==0).all()and (np.moveaxis(a,-1,1)[~g['valid']]==0).all(),'padding')
    rs=jsonread(D/'results.json');qs=jsonread(D/'late.json')
    counts=Counter();aggregate=[];full=z['full'].reshape(-1,4,11)
    for i,c,w in zip(E,C,W):
        a=test[i];hit=(full[i].argmax(-1)==label[i]).all()
        need(a['hits']==4 and a['exception']and label[w]==label[i]and gen9[i]==gen9[c]and label[c]==ref[i],'triple')
        counts['stable']+=int(hit);counts['strong']+=int(hit and a['strong'])
        counts['majorAny']+=int(hit and any(test[k]['hits']==4 and (full[k].argmax(-1)==ref[i]).all()for k in range(len(test))if gen9[k]==gen9[i]and label[k]==ref[i]))
    need(all(rs[k]==v for k,v in counts.items()),'cohort')
    for file,scores,order,stats0 in [('causal.csv',z,orig,rs['effects']['all']),('late.csv',u,idx,qs['all']['effects'])]:
        allrows=list(csv.DictReader((D/file).open(encoding='utf-8-sig')))
        template='frame' if file=='causal.csv'else 'template'
        key='margin' if file=='causal.csv'else 'gap'
        vals={}
        for r in allrows:
            k=ix9[r['id']];j=k*4+int(r['form'])*2+int(r[template]);arm=r['condition' if file=='causal.csv'else 'arm']
            arr=scores[arm];ix=j if len(arr)==len(te)else order.tolist().index(j)
            val=float(arr[ix,label[k]])-float(arr[ix,ref[k]])
            need(abs(float(r[key])-val)<1.e-5,'score csv')
            vals.setdefault(arm,[]).append(val)
        for name,weights in [('gap',dict(alias=1,wrong=-1)),('J',dict(full=1,cut=1,**({'noG':-1,'noS':-1}if file=='causal.csv'else {'mid':-1,'late':-1})))]:
            avg=sum(np.mean(vals[a])*c for a,c in weights.items())
            need(abs(avg-stats0[name]['ci'][0])<1e-6,'average')
    cr=jsonread(D/'compare.json');errors=np.load(D/'errors.npz');pr=np.load(D/'pred.npz')
    for k,tab in cr.items():
        base=errors[k][:,:,1].mean(1)
        need(abs((1-base[4]/base[:4].min())-tab['swap']['gain'][0])<2e-6,'cross score')
    # Separately evaluate saved predictions in the held template before combining any case weights.
    truth=goals(td,te);mask=valid(te);rr=np.where(mask)[0]
    for k,y in truth.items():
        for j,m in enumerate(M):
            v=pr[m+'_'+k]
            if k in ['natural','sens']:loss=((v-y[1::2])**2).mean(-1)
            else:
                err=((v-y[rr%2==1])**2).mean(-1)
                groups=rr[rr%2==1]//2
                loss=np.bincount(groups,weights=err)/np.bincount(groups)
            need(np.allclose(loss.reshape(-1,2).mean(1),errors[k][j,:,1],atol=1.e-7,rtol=1e-5),'loss')
    import json
    chart=json.loads((D/'color-rescue.html').read_text(encoding='utf8').split('const a=')[1].split('const labels')[0])
    for t,a in zip(['SAEL6','LIPR','EUGO'],chart):
        i=ix9[t];need(test[i]['names'][1]==a[0],'alias')
        for k,v in zip(['full','mid','late','cut','alias','wrong','near','other'],a[1:]):
            ids=i*4+np.arange(4)
            if k!='full':ids=np.searchsorted(idx,ids)
            need(v==''.join('黑蓝棕灰绿橙粉紫红白黄'[j]for j in u[k][ids].argmax(-1)),'chart')
    mat=jsonread(D/'materials.json')
    used=set()
    for pair in mat['selected']:
        x,y=[ix9[pair[k]]for k in ['left','right']]
        need(not used.intersection({x,y})and pair['crossClean']and gen9[x]==gen9[y]and label[x]==label[y],'protection')
        used.update([x,y])
        for j in (x,y):
            need(test[j]['hits']==test[j]['original']==4 and (full[j].argmax(-1)==label[j]).all() and np.isin(z['top'][4*j:4*j+4],p['choices'][label[j]]).all(),'dual rule')
    need(len(used)==14 and not mat['strongDifferent'],'material count')
    frozen=[*Path(__file__).parent.glob('p4589_*.py'),*[p for p in D.rglob('*')if p.is_file()and p.name!='final.json']]
    data=dict(phase=4589,time=clock(),official=False,offline=True,seal=sha(D/'seal.json'),drift=drift,units=dict(development=len(tr),test=len(te),E=len(E),primary=len(orig),follow=len(idx)),files={q.resolve().relative_to(ROOT).as_posix():sha(q) for q in sorted(frozen)})
    save(D/'final.json',data);print('local OK',len(frozen),data['units'],drift)
if __name__=='__main__':audit()
