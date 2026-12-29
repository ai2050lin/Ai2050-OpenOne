from p4704_panel import *
from p4704_predict import ci,sumg
from p4704_score import sq
def run(tag):
    f=R/tag[0]
    a=dict(np.load(f/'arms.npz'))
    i=np.arange(1024)
    z={k:center(v)for k,v in a.items()if k!='natural'}
    x=z['F000'];y=z['target'];d=y-x
    add=z['Qall']+z['bgK']+z['bgV']-2*x
    def r(u):return 1-sumg(sq(y-u))/sumg(sq(d))
    add2=z['F100']+z['F010']+z['F001']-2*x
    extra=dict(sumQKV=ci(r(add)),sumSLU=ci(r(add2)),
         allMinusNames=ci(r(z['Qall'])-r(z['F100'])),bgVminusK=ci(r(z['bgV'])-r(z['bgK'])))
    cal=np.load(prev02/tag[0]/'arms.npz')['cal'][96:].argmax(1)
    pick=np.array([row['chosen']for row in read(R/f'{tag}.json')['rows'][1024:]])
    want=cal[3*(i//32)+2*(~pick)]
    correct=want==a['natural'][1024:].argmax(1)
    use=(want!=want[i^1])&correct&correct[i^1]
    n=int(use.sum())
    extra['qualified']=dict(n=n,groups=len(set((i[use]//32).tolist())),rows=i[use].tolist(),
        hits={k:int(((v.argmax(1)==want[i^1])&use).sum())for k,v in z.items()})
    print(tag,'detail',list(extra.items())[:4],'qualified',n,extra['qualified']['hits'])
    write(R/f'{tag}_diag.json',extra)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:run(tag)
