"""Split 15-word responses into 11 colour, 4 season, and between-set contrasts."""
from p4730_score import *
def main(tag):
    d=R/tag
    y=data(d,'own')[0]
    g=genus[np.arange(N*4)//4]
    src=np.load(d/'axes.npy')
    results={}
    def calc(z):
        x,e,r,n,m=z
        items={}
        for name,f in [('raw',lambda x:x),('individual',lambda x:(x[:,0]-x[:,1])*.5)]:
            xx,ee,rr,nn,mm=map(f,(x,e,r,n,m))
            control=(ss(nn)+ss(mm))*.5
            den=ss(xx)
            items[name+'_netR']=(dot(xx,rr),den)
            items[name+'_normE']=(ss(ee),den)
            items[name+'_normR']=(ss(rr),den)
            items[name+'_cross']=(2*dot(rr,ee),den)
            items[name+'_fraction']=(den,ss(f(y[0])))
            items[name+'_rand']=(control,den)
        return stats(g,items)
    results['color']=calc(center(y[...,:11]))
    results['season']=calc(center(y[...,11:]))
    results['gap']=calc((y[...,:11].mean(-1)-y[...,11:].mean(-1))*np.sqrt(44/15))
    for k in ('raw','individual'):
        assert abs(sum(z[k+'_fraction'][0]for z in results.values())-1)<1.e-8
    # Separate each of the four fixed perturbations without retuning.
    for j in range(4):
        tmp=calc(y[...,j,:])
        results[str(j)]={k:a for k,a in tmp.items()if not k.endswith('fraction')}
    write(d/'competition.json',results)
    for k,v in results.items():print(k,*[round(v[z][0],4) for z in ('raw_netR','individual_netR','individual_rand')])
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:main(tag)
