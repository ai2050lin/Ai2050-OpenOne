"""Recount D forecasts using two distinct routes in the archived ring."""
from p4648_base import *

def paths(tag):
    check_write(X,1<<24)
    stage=valid48(tag)
    saved=np.load(stage/'pred.npz')
    raw=np.load(stage/'test.npz')['D'].astype(float)
    source=verified45(tag[0]+'map1')
    old_index=np.load(source/'index.npz')
    old_pairs=old_index['pairs'][old_index['test']]
    old_y=np.load(source/'test.npy').astype(float)
    old_d=centre(old_y[:,7]-old_y[:,0])
    old={(int(i),int(j)):(u-v)/2 for (i,j),u,v in zip(old_pairs,old_d,old_d[np.arange(len(old_d))^1])}
    row=read(X/'panel.json')
    edges={}; primary=[]; alternate=[]; gap=[]; fam=[]; length=[]
    for group in row['groups']:
        after={a:b for a,b,c in group['tree']}
        first,last=group['closing']
        after[first]=last
        for a,b,_ in group['chords']:
            c=a
            first_path=[]
            while c!=b:
                d=after[c]
                first_path.append((c,d))
                c=d
                assert len(first_path)<len(after)
            c=b
            second_path=[]
            while c!=a:
                d=after[c]
                second_path.append((c,d))
                c=d
                assert len(second_path)<len(after)
            assert set(first_path).isdisjoint(second_path)
            l=np.stack([old[e] for e in first_path]).sum(0)
            r=-np.stack([old[e] for e in second_path]).sum(0)
            if tuple(group['closing']) in first_path:
                l,r=r,l
                first_path,second_path=second_path,first_path
            primary.append(l)
            alternate.append(r)
            gap.append(l-r)
            fam.append(row['rows'][a]['family'])
            length.append([len(first_path),len(second_path)])
            edges[a,b]=len(primary)-1
    primary,alternate,gap,fam,length=map(np.asarray,[primary,alternate,gap,fam,length])
    a,b=saved['chords'][:,:2].T
    assert np.max(abs(primary-(saved['zd'][b]-saved['zd'][a])))<1e-10
    change=centre(raw[:,:,1]-raw[:,:,0])
    y=(change[:,0]-change[:,1])/2
    def gain(hat,use):
        return ratio(fam[use],(sq(y)-sq(y-hat))[use],sq(y)[use])
    q=np.ones(len(fam),dtype=bool)
    short=np.where((length[:,0]<=length[:,1])[:,None],primary,alternate)
    long=primary+alternate-short
    out=dict(n=len(y),first=gain(primary,q),second=gain(alternate,q),
        mean=gain((primary+alternate)/2,q),closer=gain(short,q),farther=gain(long,q),
        disagreement=ratio(fam,sq(gap),sq(y)),relativeTreeVsSecond=ratio(fam,sq(y-alternate)-sq(y-primary),sq(y)))
    triangles=[]
    for g in row['groups']:
        f=row['rows'][g['vertices'][0]]['family']
        for a,b,c in itertools.combinations(g['vertices'],3):
            if (a,b) in edges and (b,c) in edges and (a,c) in edges:
                triangles.append((f,[edges[a,b],edges[b,c],edges[a,c]]))
    if triangles:
        ix=np.array([i for f,i in triangles])
        energy=sq(y[ix]).sum(1)
        curl=sq(y[ix[:,0]]+y[ix[:,1]]-y[ix[:,2]])
        out['allNewTriangles']=dict(n=len(ix),family=len(set(f for f,i in triangles)),
             relative=ratio(np.array([f for f,i in triangles]),curl,energy))
    write(X/(tag+'_paths.json'),out)
    print(tag,out)
if __name__=='__main__':
    paths(sys.argv[1])

