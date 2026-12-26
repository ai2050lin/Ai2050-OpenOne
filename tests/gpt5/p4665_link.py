"""Within-category association of the geometric advantage and matched V response, exploratory."""
from p4665_eval import *
def center(v):
    a=v.copy()
    for c in levels:a[cats==c]-=v[cats==c].mean()
    return a
def calc(x,y):
    def corr(a,b):
        den=(boot@(a*a)* (boot@(b*b)))**.5
        return [float((a@b)/np.linalg.norm(a)/np.linalg.norm(b)),*np.percentile((boot@(a*b))[den>0]/den[den>0],[2.5,97.5]).tolist()]
    return dict(raw=float(np.corrcoef(x,y)[0,1]),centered=corr(center(x),center(y)))
def analyze(tag):
    doc,d=get(tag)
    ids=np.array([[[a[k]for a in doc['arms']if a['mode']==m]for k in ['rec','donor']]for m in ['alias','peerX','farX']])
    table=list(csv.DictReader((B/(tag+'_equal.csv')).open(encoding='utf-8-sig')))
    e=np.array([[float(r[k])for k in ['alias','peerX','farX']]for r in table]).reshape(N,2,3).mean(1)
    out={}
    for k in [0,4,8]:
        x=unit(np.load(d/f'early{k}.npy')[:,0].astype(float))
        sim=(x[ids[:,0]]*x[ids[:,1]]).sum(-1).reshape(3,N,2).mean(2)
        out[str(k)]={key:calc(sim[j]-sim[j+1],e[:,j+1]-e[:,j]) for j,key in enumerate(['identity','category'])}
    write(B/(tag+'_link.json'),out)
    print(tag,np.round([a['identity']['centered']for a in out.values()],3),np.round([a['category']['centered']for a in out.values()],3))
if __name__=='__main__':analyze(sys.argv[1])
