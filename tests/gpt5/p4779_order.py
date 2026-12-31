"""Secondary readouts, fixed after inspecting pooled outcomes. Not additional validation."""
from p4779_stats import *
import p4779_stats as d
def main():
    d.load()
    out={}
    for base,sel in [('all',d.valid),('LR',lex==0),('XY',lex==1),('letter',mode==0),('role',mode==1)]:
        i=a[sel&d.valid];u=d.U[:,0]
        g=d.gain
        z={}
        for k,f,offset in [('rank',rank,8),('token',idx%2,12),('topic',topic,5)]:
            # Changing only one of the orthogonal factors may change multiple input variables.
            r=i[f[i]==1];ref=r^offset
            assert (f[ref]==0).all()
            for q in [rank,idx%2,topic]:
                if not np.array_equal(q,f):assert (q[r]==q[ref]).all()
            z[k]=dict(n=len(r),up=int(((u[r]>0)&(u[ref]<0)).sum()),down=int(((u[r]<0)&(u[ref]>0)).sum()),
                signMatch=int(((u[i]>0)==f[i]).sum()),u=ci(u-u[a^offset],r),gain=ci(g-g[a^offset],r))
        r=i[(rank[i]==1)&(idx[i]%2==1)]
        z['positionByToken']=ci(g-g[a^8]-g[a^12]+g[a^4],r)
        z['direction']={k:ci(d.m[:,j(k)]-d.m[:,j('off3')],i)for k in ['fixGU','fixorder','fixtopic','fixwrong']}
        z['gateControl']=int((np.sign(d.G[i,0])!=np.sign(d.G[i,j('off3')])).sum())
        z['sameWinnerUpProduct']=int((d.ids[i,j('fixU'),0]==d.ids[i,j('fixGU'),0]).sum())
        z['returnFraction']=float(g[i].mean()/d.E[i,j('off3')].mean())
        out[base]=z
    data=[]
    for key,sub in [('all',d.valid),('LRletter',(lex==0)&(mode==0)),('LRrole',(lex==0)&(mode==1)),
                    ('XYletter',(lex==1)&(mode==0)),('XYrole',(lex==1)&(mode==1))]:
        for arm in ['clean','off1','off2','off3','off4','off5','off6','off7','back24','back27','backpair','control','ctl15','ctl17']:
            b=j(arm);u=d.U[:,b]
            for name,f,off in [('second',rank,8),('RY',idx%2,12),('weather',topic,5)]:
                i=a[d.valid&sub&(f==1)]
                delta=u-u[a^off]
                native=d.U[:,0]-d.U[a^off,0]
                beta=ci(delta,i);change=ci(delta-native,i)
                data.append(dict(group=key,arm=arm,contrast=name,n=len(i),mean=beta[0],lo=beta[1],hi=beta[2],
                    change=change[0],changeLo=change[1],changeHi=change[2],positive=int((delta[i]>0).sum())))
    table('routing.csv',data)
    write(R/'posthoc.json',out)
if __name__=='__main__':main()
