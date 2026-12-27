"""Exploratory label-free grouping after primary readout. Number of groups fixed to 8."""
from p4691_geometry import *
from scipy.cluster.hierarchy import linkage,cut_tree
def partition(x,y):
    # Permute before clustering so row order cannot break ties in favour of classes.
    perm=np.random.default_rng(932).permutation(len(x))
    branch=linkage(x[perm],method='ward')
    labels=cut_tree(branch,n_clusters=8).ravel()[np.argsort(perm)]
    centers=unit(np.stack([x[labels==i].mean(0) for i in range(8)]))
    return (y@centers.T).argmax(1)
def ari(a,b):
    def count(x):
        n=np.bincount(x)
        return n@(n-1)/2
    obs=count(8*a+b)
    expected=count(a)*count(b)/(len(a)*(len(a)-1)/2)
    return (obs-expected)/(.5*(count(a)+count(b))-expected)
def measure(tag):
    out={}
    for depth in levels:
        for name,ss in [('name',slice(0,1)),('suffix',slice(2,6))]:
            if depth==0 and name=='suffix':continue
            x,y=[np.load(d/f'f{depth}.npy').astype(float).reshape(n,2,6,-1)[:,:,ss].reshape(n,2,-1) for d,n in [(B/(tag[0]+'t'),72),(B/tag[0],96)]]
            votes=[]
            for bank in [x,*x.reshape(3,24,2,-1)]:
                a,b=bank.mean(0)
                votes.append(partition(unit(bank[:,0]-a),unit(y[:,1]-b)))
            match=[ari(a,test_labels)for a in votes]
            rotation=[ari(votes[i],votes[j]) for i,j in [(1,2),(2,3),(3,1)]]
            out[name+str(depth)]=dict(assignment=np.stack(votes).tolist(),ari=match,rotation=rotation)
            print(tag,name,depth,np.round(match,3),np.round(rotation,3))
    write(B/f'{tag}_blind.json',out)
if __name__=='__main__':
    for tag in models:measure(tag)
