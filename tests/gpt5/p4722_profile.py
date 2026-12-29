"""Exploratory diagnosis of conditioning versus scale. No dose selected on validation."""
from p4722_score import *
def explore(tag):
    d=R/tag
    output={}
    v=np.load(d/'test.npz')
    # least squares dose learned independently for each source, target on short wording
    for f in [f for f in v.files if f.startswith('scores')]:
        s=v[f].astype('float64')
        stats=[]
        for a,b in itertools.permutations(range(4),2):
            lo,hi=ranges[b];u=1+a*7
            gap=lambda i:center(diff(s[i,:,:,b,lo:hi])-diff(s[u,:,:,b,lo:hi]))
            y=gap(0);x=gap(u+1)
            dot=lambda x,y:(x*y).sum(-1)
            train=(x[dev]*y[dev]).sum()/np.square(x[dev]).sum()
            train=float(np.clip(train,0,1))
            def calc(x):
                energy=dot(y,y)[test].sum()
                return [float(np.sum(dot(x,y)[test])/energy),float(np.sum(dot(x,x)[test])/energy),
                        float(np.sum(dot(x,y)[test])/(np.linalg.norm(x[test])*np.linalg.norm(y[test]))),
                        float(1-np.sum(dot(train*x-y,train*x-y)[test])/energy)]
            stats.append(dict(src=a,dst=b,scale=train,real=calc(x),shuffled=calc(gap(u+6)),random=calc(gap(u+5))))
        output[f]=stats
        print(tag,f,'projection,relative energy,cosine,offline scaled R',np.mean([x['real']for x in stats],axis=0).round(4),
              'mean scale',round(np.mean([x['scale']for x in stats]),3))
    write(d/'profile.json',output)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:explore(tag)
