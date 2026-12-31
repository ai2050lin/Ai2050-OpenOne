"""CPU verification of donor assignments, equal-energy rescues, output and earlier window replication."""
import p4778_stats as d
from p4778_stats import *
def audit(start):
    p=np.load(part(start))
    ii=a[start:start+256];ll=np.arange(len(ii));o=p['option']
    assert np.isfinite(o).all() and np.isfinite(p['logits']).all()
    assert np.all(p['logits'][:,:,0]>=o.max(-1)-.00001)
    bad=[]
    for h,key in enumerate(['clean','replay']):
        delta=(ii[p['ids'][:,h,0]!=p['orig_ids'][:,0]]).tolist()
        if start==1792:assert delta==read(diag/'status.json')[key]['bad']
        else:assert not delta
        bad.extend(delta)
    replay=float(abs(o[:,:2]-p['orig_option'][:,None]).max());assert replay<.03
    pg=p['gate'];pu=p['up'];ps=pg/(1+np.exp(-pg));z=p['before'];ap=p['applied']
    prod=float(abs(ps*pu-z).max());assert prod<.002
    assert abs(z[0]-p['18M'][:,0]).max()<.002
    assert abs(p['enter17'][0]-p['17H']).max()<.002
    assert abs(p['z31']-p['gate31']/(1+np.exp(-p['gate31']))*p['up31']).max()<.002
    for l in range(14,21):
        for k in 'HM':
            r,s,q=p[f'{l}{k}amp'].T
            assert np.allclose(r,s*q,atol=.001,rtol=.001)
    for k,op in spec.items():
        if 'xor'in op:
            b=ii^op['xor']
            assert np.all(slot[ii]==slot[b]) and np.all(panel[ii]==panel[b])
            if k!='replay':
                assert np.all(mode[b]!=mode[ii])
                assert np.all(topic[b]==topic[ii]^int(k[-2])) and np.all(idx[b]==idx[ii]^int(k[-1]))
    err=[]
    for key in ['15','17','both']:
        g=j(key)
        for suffix in ['G','U','GU','wrong','equal']:
            b=j(key+suffix)
            # no differences before intervention within identical upstream conditions
            assert abs(pu[g]-pu[b]).max()<.001 and abs(pg[g]-pg[b]).max()<.001
            if suffix=='G':assert np.allclose(ap[b],ps[0]*pu[b],atol=.001)
            if suffix=='U':assert np.allclose(ap[b],ps[b]*pu[0],atol=.001)
            if suffix=='GU':assert np.array_equal(ap[b],p['18M'][:,0])
            if suffix=='wrong':assert np.array_equal(ap[b],p['18M'][ll^8,0])
        for b in [j(key+'equal')]+([j('bothanti')]if key=='both'else []):
            dif=abs(p['peerAfter'][b]-p['peerBefore'][b])
            err.append(float(abs(dif-p['ratio']*abs(p['18M'][:,0]-z[b])).max()))
    assert max(err)<.001
    assert (ap[j('zero')]==0).all()
    assert np.array_equal(ap[j('bothcross')],p['18M'][ll^2,0])
    assert np.array_equal(ap[j('bothcrossBad')],p['18M'][ll^10,0])
    return dict(start=start,bad=bad,replay=replay,product=prod,norm=max(err))
def previous():
    old=read(old77/'rows.json');od=read(old77/'llama.json')
    ix=a[panel=='old'];ind=[rows[r]['parent'] for r in ix]
    for r,u in zip(ix,ind):
        assert old[u]['text']==rows[r]['text']and doc['seq'][r]==od['seq'][u]
    paths=[old77/('main3'if i else 'main2')/f'part{i}.npz'for i in range(0,1536,384)]
    parts=[np.load(k)for k in paths]
    aa=list(read(old77/'main3/arms.json'))
    y=np.concatenate([p['ids'][:,:,0]for p in parts])[ind]
    o=np.concatenate([p['option'][:,:,2:4]for p in parts])[ind]
    report={}
    for key in ['clean']+[k+h for k in ['mid','full']for h in ['00','01','10','11']]:
        change=int((d.ids[ix,j(key)]!=y[:,aa.index(key)]).sum())
        e=float(abs(d.opts[ix,j(key),6:8]-o[:,aa.index(key)]).max())
        report[key]=[change,e,ix[d.ids[ix,j(key)]!=y[:,aa.index(key)]].tolist()]
        assert e<.03,(key,change,e)
    return report
def verify():
    v=read(R/'conclusion.json')['results'];n=0
    with (R/'case_results.jsonl').open(encoding='utf8') as rr:
        for text in rr:
            x=json.loads(text);n+=1
            if x['panel']=='pilot':continue
            r=x['row']
            assert x['text']==rows[r]['text'] and x['tokens']==doc['seq'][r]
            for k,key in enumerate(arms):
                z=x['acts'][key]
                assert z['top3'][0]==d.ids[r,k]and abs(z['goal']-z['other']-d.m[r,k])<1e-5
    assert n==2432
    for tag in ['new','old']:
        for h,name in enumerate(names2):
            i=a[(mode==h)&(panel==tag)];s=v[tag][name]['all']
            for k,key in enumerate(arms):
                assert s['arms'][key]['ok']==int((tokens[idx[i]]==d.ids[i,k]).sum())
                assert abs(s['arms'][key]['margin'][0]-d.m[i,k].astype(float).mean())<1e-6
            for k in windows:
                assert abs(s['window'][k][0]-(d.m[i,j(k+'01')]-d.m[i,j(k+'10')]).astype(float).mean())<1e-6
    print('cases',n)
if __name__=='__main__':
    if len(sys.argv)>1:print(audit(int(sys.argv[1])))
    else:
        checks=[audit(i)for i in range(0,2048,256)]
        d.load_data();report=previous();verify()
        print(checks,report)
        bad=sorted(set(sum([x['bad'] for x in checks],[])+sum([z[2]for z in report.values()],[])))
        keep=(panel=='old')&~np.isin(slot,slot[bad])
        summaries={k:{name:d.assess(a[mask&(mode==h)]) for h,name in enumerate(names2)} for k,mask in [('first48',(panel=='old')&(a<1792)),('filtered',keep)]}
        if not (R/'strict.json').exists():write(R/'strict.json',dict(bad=bad,exclusions=slot[bad].tolist(),summaries=summaries))
        if not (R/'audit.json').exists():write(R/'audit.json',dict(checks=checks,previous=report))
