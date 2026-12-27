"""Post hoc influence checks: trim one group and restrict to genuinely weak donors."""
from p4694_mechanism import *
def check(tag):
    doc,z,p,l=load(tag)
    idx=cells(len(z['base'])//4)
    i,j=np.array(doc['edges']).T
    g=i[idx[:,0]]//8
    y=center(z['base'])
    c=contrast(center(z['dynamic']),idx)
    low=gap(y[j[idx[:,0]]])<=1
    low2=gap(y[j[idx[:,1]]])<=1
    stats={}
    for k in ['cut19','cut25','cut31','cut35']:
        other=contrast(center(z[k]),idx)
        a,b=dot(c,c)-dot(other-c,other-c),dot(c,c)
        leave=(a.sum()-np.bincount(g,weights=a))/(b.sum()-np.bincount(g,weights=b))
        stats[k]={'leaveRange':[leave.min(),leave.max()],'bothWeak':ratio(a[low&low2],b[low&low2],g[low&low2]),'count':int(sum(low&low2))}
    idx=np.arange(sum(g>=0)//2*4).reshape(-1,4)
    a,b=[contrast(center(z[k]),idx) for k in ['own','cross']]
    share=lambda x:np.sum(x*x,1).reshape(-1,6).sum(1)
    x,y=share(a+b),share(a-b)
    stats['sensitivity']=dict(groups=int((x>y).sum()),share=ci(x/(x+y)))
    write(B/f'{tag}_robust.json',stats)
    print(tag,stats)
if __name__=='__main__':
    for tag in models:check(tag)
