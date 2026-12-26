from p4627_atlas import *
def main():
    check_write(U,1<<24)
    d=read(U/'design.json');rr=mainrows(d);src=verify27('label1')
    a=read(src/'audit.json');y=np.load(src/'y.npy').astype(float)
    results={}
    for k,label in [(0,'flower'),(2,'order')]:
        ids=[j for j,i in enumerate(a['ix'])if rr[i]['k']==k]
        z=y[:,ids].reshape(8,-1,4,2,13)
        pairs=[d['pairs'][rr[a['ix'][i]]['pair']]for i in ids[::8]]
        values=[];rows=[]
        for i,r in enumerate(pairs):
            p,q=[o['truth'][k]+(11 if k==2 else 0)for o in r['objects']]
            diff=(z[:,i,:,:,p]-z[:,i,:,:,q]).mean(1)
            g=(diff[:,0]-diff[:,1])/2
            values.append(g)
            rows.append(dict(group=r['group'],names=[o['names'][0]for o in r['objects']],gap=g.tolist()))
        x=np.stack(values)
        assert np.allclose(x.mean(0),np.array(a['results'][label]['signed'])[:,0],atol=1e-5)
        b=x[:,3]-x[:,4]
        results[label]=dict(positive=int((b>0).sum()),median=float(np.median(b)),leave1=[float((b.sum()-v)/(len(b)-1)) for v in b],rows=rows)
        for key0,bad in ([('same_genus',lambda n:n[0].split()[0]!=n[1].split()[0]),('no_conifers',lambda n:n[0].split()[0] in ['Pinus','Juniperus'])] if k==0 else [('no_cues',lambda n:re.search('oppos|oppon|altern',' '.join(n).lower())),('no_strong',lambda n:re.search('oppos|altern',' '.join(n).lower()))]):
            keep=np.array([not bad(r['names'])for r in rows])
            results[label][key0]=dict(n=int(keep.sum()),r_ew=ci(b[keep]),natural=ci(x[keep,0]))
            print(label,key0,results[label][key0])
    write(U/'robust.json',results)
if __name__=='__main__':main()
