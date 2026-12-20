"""Secondary factorial contrast on the five existing name-specific K/V and per-head perturbations."""
from p4541_route import *
def run(d,write):
    X=fields('eval');m=X['meta'];root=DIR/'source/local';idx,tags,z,v=measured(X,root)
    L=center(v[:,:,:11]);A=win(L)
    goals=dict(KV=(2,3,4),pinHeads=(15,16,1),nameV=(13,14,3),nameK=(17,18,2),tailAndRest=(7,8,3),sameAndChanged=(20,21,3))
    rows=[];strict=[]
    base=np.arange(5808).reshape(726,2,2,2)
    for scope in ['primary','same']:
        ix=base[tags==scope];ab=idx[ix];gold=m['gold'][ab];ok=A[ix,0]==gold
        for k in (1,2,3,4,7):
            new=A[ix,k];moved=(new==gold[:,:,:,::-1])
            start=ok.all((1,2,3))
            strict.append(dict(pool=scope,pairs=len(ix),arm=ARMS41[k],start=int(start.sum()),
                correct=int((new==gold).all((1,2,3)).sum()),lost=int((start&~(new==gold).all((1,2,3))).sum()),
                anySideLost=int((ok&(new!=gold)).any((1,2,3)).sum()),bothReversed=int((start&moved.all((1,2,3))).sum())if scope=='primary'else ''))
        for i in [0,1]:
            for j in [0,1]:
                use=ix[:,i,j];a=idx[use[:,0]]
                agg=group(m['family'][a],m['genus'][a])
                for measure,values in [('final',L),('head28',unpack(z['post28']))]:
                    Y=values[use]-values[use,:1]
                    for name,(p,q,both)in goals.items():
                        if measure=='head28'and name!='KV':continue
                        T=Y[:,:,both];e=sq(T).mean(1);I=T-Y[:,:,p]-Y[:,:,q]
                        row=dict(pool=scope,reg=i,order=j,kind=measure,test=name)
                        ratios(row,agg,R=(e-sq(I).mean(1),e),signed=(dot(I,T).mean(1),e),
                            first=(dot(T,Y[:,:,p]).mean(1),e),second=(dot(T,Y[:,:,q]).mean(1),e),
                            nonadd=(sq(I).mean(1),e),cross=(2*dot(Y[:,:,p],Y[:,:,q]).mean(1),e))
                        rows.append(row)
    check41(d,'factor.csv',rows,write);check41(d,'strict.csv',strict,write)
    print([(r['reg'],r['order'],r['kind'],r['test'],round(r['R'],3))for r in rows if r['pool']=='primary'and r['test']in ('pinHeads','KV')])
if __name__=='__main__':
    p=plan(dict(test='Post hoc distinguish interaction at final scores from K and V manipulation, sum of changes relative to clean, R scored against joint. No search or fit. Overlap for four correct cells among different/same pairs; zeros not generalization.'),['bridge','source','route','factor'],['source','paired'])
    cpu('factor',p,run)
