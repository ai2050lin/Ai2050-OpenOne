"""Re-score the realized effect of smaller doses against fixed-dose controls."""
from p4722_score import *
def score(tag):
    d=R/'gain'/tag
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    k=round(describe(tag)['blocks']*.85)
    old=np.load(R/tag/'test.npz')
    x=np.load(d/'gain.npz')
    assert np.array_equal(old['idx'][test].flatten(),x['idx'])
    v=x['scores'].astype('float64')
    ref=old['scores'+str(k)][:,test]
    assert abs(ref[0]-v[0]).max()<.005
    sq=[];equal=[];estimate=[];truth=[]
    for a,b in itertools.permutations(range(4),2):
        lo,hi=ranges[b];ii=1+a*6
        assert abs(ref[1+7*a:3+7*a]-v[ii:ii+2]).max()<.005
        nat=center(diff(v[0,:,:,b,lo:hi]))
        changed=np.stack([center(diff(z[:,:,b,lo:hi])) for z in v[ii:ii+6]])
        delta=changed-nat
        sq.append(np.sum(delta**2,axis=-1))
        pred=changed[0]+(changed[1]-changed[0])*x['coeff'][a,b]
        estimate.append([np.sum((changed[3]-pred)**2)/np.sum((changed[3]-changed[0])**2) if x['coeff'][a,b]>0 else None])
        for j,g in enumerate(test):
            i,l=[z['gold'][b]for z in pairs[g]['pair']]
            if not i or not l:continue
            arm=v[[0,*range(ii,ii+6)],j,:,b]
            if i==l:
                right=np.isin(arm[...,lo:hi].argmax(-1)+lo,[vocab.index(z)for z in i])
                equal.append([g,a,b,int(right[0].sum()),*(right[0]&~right[1:]).sum(1)])
            elif not set(i)&set(l):
                truth.append([g,a,b,*margins(arm,pairs[g],b)])
    sq=np.array(sq)
    rng=np.random.default_rng(4722)
    z=rng.multinomial(len(test),np.ones(len(test))/len(test),size=5000)
    def agg(w):
        r=w@sq.reshape(-1,len(test)).T
        r=r.reshape(-1,12,6)
        return (1-r/r[:,:,:1]).mean(1)
    val=agg(np.ones((1,len(test))))[0]
    boot=agg(z)
    box={}
    for name,j in zip(['zero','same','half','reverse','random'],[0,1,2,4,5]):
        box[name]=[float(val[3]-val[j]),*np.quantile(boot[:,3]-boot[:,j],[.025,.975]).tolist()]
    mat=1-sq.sum(-1)/sq.sum(-1)[:,:1]
    name=['original','ko','full','half','trained','reverse','random']
    for data,file,cols in [(truth,'truth',name),(equal,'damage',['originalCorrect',*name[1:]])]:
        with (d/(file+'.csv')).open('w',newline='')as h:
            c=csv.writer(h);c.writerow(['pair','source','target',*cols]);c.writerows(data)
    result=dict(mean=val.tolist(),paired=box,by_cell=mat.tolist(),scale=x['coeff'].tolist(),linear_error=estimate,
                original_and_damage=np.array(equal)[:,3:].sum(0).tolist(),senecio=[z[3:]for z in truth if z[:3]==[1,0,3]][0])
    print(tag,np.round(val,4),np.round(box['zero'],4),np.round(box['half'],4),result['original_and_damage'],flush=True)
    write(d/'result.json',result)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:score(tag)
