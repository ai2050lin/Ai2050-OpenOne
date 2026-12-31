"""Single-label substitution. Post primary data. English and fixed demos only."""
from p4770_stats import resample
from p4770_panel import *
C=R/'cross'
def interval(v):
    assert len(v)==32
    return [float(v.mean()),*np.percentile(resample(32)@v,[2.5,97.5]).tolist()]
def main():
    rows=read(R/'cross_input.json');rs=rows['rows'];doc=read(R/'llama.json')
    arms=read(C/'arms.json');j=arms.index
    l=[np.load(C/f'part{k}.npz')for k in (0,512)]
    assert not any(len(p['changed'])for p in l)
    def a(k):return np.concatenate([p[k]for p in l])
    r=np.arange(len(rs));city,co=[np.array([doc['words'].index(x['options'][i])for x in rs])for i in [0,1]]
    target=np.array([doc['cols'][doc['words'].index(x['answer'])][0]for x in rs])
    y=a('option');m=y[r,:,city]-y[r,:,co];d=m[:,:1]-m
    win=a('ids')[:,:,0];hit=win==target[:,None];zz=a('z')[:,l[0]['units'].tolist().index(11873)]
    out=dict(run='P4770/supplement/'+sha(R/'cross_seal.json')[:16],arms=arms,protocol='post hoc panel, new names, fixed arm selection',parent=sha(release/'llama.json'))
    for k,key in enumerate(['city','country']):
        o=out[key]={};grid={}
        for u in [0,1]:
            for v in [0,1]:
                i=np.array([h for h,x in enumerate(rs)if (x['category'],x['u'],x['v'])==(k,u,v)])
                assert (np.array([rs[h]['obj']for h in i]).reshape(-1,4)==np.arange(k,64,2)[:,None]).all()
                def avg(x):return x[i].astype(float).reshape(-1,4).mean(1)
                grid[u,v]=avg(d[:,j('u11873')])
                f=' vs '.join(rs[i[0]]['options'])
                e=o[f]=dict(n=len(i),z=interval(avg(zz)),negative=int((zz[i]<0).sum()),effect={lab:interval(avg(d[:,idx]))for idx,lab in enumerate(arms)},correct={lab:int(hit[i,idx].sum())for idx,lab in enumerate(arms)},restore11873=interval(avg(m[:,j('only11873Back')]-m[:,j('off')])),headRestoration={lab:interval(avg(abs(d[:,j(lab)])-abs(d[:,j(lab+'11873')])))for lab in ['name','choice','both']})
                print(key,f,np.round([e['z'][0],e['effect']['off'][0],*e['effect']['u11873'],e['restore11873'][0],e['effect']['reverse11873'][0]],4),[e['correct'][arm] for arm in ['clean','off','u11873','only11873Back','reverse11873']],e['negative'])
        o['loss_country']=interval(grid[0,0]-grid[0,1]);o['loss_city']=interval(grid[0,0]-grid[1,0])
        o['difference']=interval(grid[1,0]-grid[0,1])
        print(key,o['loss_country'],o['loss_city'],o['difference'])
    with (R/'cross_cases.jsonl').open('w',encoding='utf8')as fp:
        for i,x in enumerate(rs):
            v=dict(run=out['run'],row=i,**x,inputIds=rows['seq'][i],region=rows['reg'][i],selection=int(target[i]),correct=hit[i].tolist(),topByArm=win[i].tolist(),margin=m[i].tolist(),file=f'cross/part{i//512*512}.npz',index=i%512)
            fp.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n')
    out['evidence']={u:sha(R/u)for u in ['cross_seal.json','cross/done.json','cross_cases.jsonl','cross_protocol.md']}
    write(release/'cross.json',out)
if __name__=='__main__':main()
