from p4728_score import *
def signed_score(t):
    d=R/t
    pred=np.load(d/'signed.npz')
    obj={}
    for fmt,style in enumerate(['reported','typical']):
        z=np.load(d/f'stages{fmt}.npy')[-1].astype(float)
        y=center(((z[1:9:2]-z[2:9:2])/2)[...,words]).reshape(4,512,2,2,2,15).transpose(1,0,2,3,4,5)
        y=y.mean((2,3)).transpose(0,2,1,3)
        base=np.load(d/f'target{fmt}.npz')['H']
        mean=targets(t)['H'].mean(0)
        w=W(128);null=w@mse(group(base-mean))
        obj[style]={}
        for key in pred.files:
            a=pred[key][512*fmt:512*(fmt+1)]
            c=(unit(y.reshape(512,-1))*unit(a.reshape(512,-1))).sum(-1)
            est=shape(a@a.swapaxes(-1,-2))
            s=w@mse(group(base-est[:,None,None]))
            obj[style][key]=dict(cos=ci(w@c.reshape(128,4).mean(-1)),gain=ci(1-s/null))
    print(t,obj['reported']);write(d/'signed.json',summarize(obj))
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:signed_score(t)
