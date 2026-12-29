"""Post hoc audits of reversals and dependence on the four-object center."""
from p4747_score import *
def audit(tag):
    d=R/tag;doc=read(prev/(tag+'.json'));m=np.load(d/'computed.npz')
    lab=m['lab'];ok=m['winners']==lab;yy=np.load(d/'chain.npz')
    voc=yy['tokens'][:,:,0]==np.array(doc['cols'])[lab,0]
    idx=np.arange(N);length=np.array([len(z['N'])for z in doc['rows'][:N]])
    g=(length==1).reshape(-1,4,2)
    all1=np.repeat(g.all(1,keepdims=True),4,axis=1).ravel()
    masks=dict(all=idx>=0,single=length==1,groupSingle=all1,multi=length>1,clean=m['mask'],known=ok[0].reshape(-1,8).all(1).repeat(8))
    e=m['errors'];P=np.load(d/'pred.npy',mmap_mode='r')
    diff=np.linalg.norm(P[0]-P[1],axis=(0,2))
    h=np.load(prev/tag/'history.npz')['trace'][-1,:,:N].copy()
    displacement=np.linalg.norm(h[0]-h[1],axis=1)
    def paired(z,ref,hit):
        loss=z&hit[0]&~hit[ref]
        a,b,c,p=(19,20,21,22) if ref==16 else (3,4,5,6)
        return dict(lost=int(loss.sum()),both=int((loss&hit[a]&hit[b]).sum()),
            Xunique=int((loss&hit[a]&~hit[b]).sum()),Zunique=int((loss&~hit[a]&hit[b]).sum()),
            Lunique=int((loss&hit[p]&~hit[c]).sum()),Tunique=int((loss&~hit[p]&hit[c]).sum()),
            example=np.where(loss&hit[a]&~hit[b]&hit[p]&~hit[c])[0].tolist(),
            reverse=np.where(loss&~hit[a]&hit[b])[0].tolist())
    result={}
    for name,v in masks.items():
        if not v.any():continue
        result[name]=dict(n=int(v.sum()),upstreamRMS=float(np.sqrt((displacement[v]**2).mean())),
            downstreamRMS=float(np.sqrt((diff[v]**2).mean())),y=e[:,v].mean(1).tolist(),blocked=paired(v,16,ok),
            blockedFull=paired(v,16,voc),delete=paired(v,1,ok),deleteFull=paired(v,1,voc))
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    real=[0,16,17,18,19,20,21,22]
    examples={}
    for i in [355,331,*result['all']['blocked']['reverse'][:2]]:
        examples[str(i)]=dict(row=doc['rows'][i],arms=real,logits=yy['logits'][real,i,:11].tolist(),
               cap=[vocab[int(a)]for a in m['winners'][real,i]],tokens=[tok.decode([int(a)])for a in yy['tokens'][real,i,0]])
    write(R/f'{tag}_effects.json',dict(sets=result,examples=examples))
    print(tag,result['all']['blocked'],result['single']['upstreamRMS'],result['single']['downstreamRMS'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:audit(tag)
