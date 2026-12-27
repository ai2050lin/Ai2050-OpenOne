"""Do class relations recur when both the question and the reference set change?"""
from p4691_predict import *
from p4690_stats import ci
test_labels=np.tile(np.repeat(np.arange(8),3),4)
ref_labels=np.repeat(np.arange(8),3)
def hit(scores):
    top=scores==scores.max(-1,keepdims=True)
    return top[np.arange(len(scores)),test_labels]/top.sum(-1)
def report(scores):
    rates=np.array([hit(a)for a in scores])
    return dict(vote=ci(hit(scores.mean(0))),packs=rates.mean(1).tolist(),
                consistent=float((rates==1).all(0).mean()))
def trigrams(w):
    x='^'+w+'$'
    return set(x[i:i+3]for i in range(len(w)))
def spelling(tag):
    tr,te=[[r['word']for r in read(B/f'{tag}_{part}.json')[::2]]for part in ['dev','test']]
    def overlap(a,b):
        x=trigrams(a);y=trigrams(b)
        return len(x&y)/len(x|y)
    return np.array([[overlap(a,b)for a in te]for b in tr]).reshape(3,8,3,96).mean(2).transpose(0,2,1)
def compare(train,test):
    # Unlabelled geometry: before inspecting labels measure test-to-reference cosine.
    # Category labels used only at scoring for k-NN. Centroids are supervised probes.
    centroids=[];top3=[];orient=[];relations=[]
    for bank in train:
        mu=bank.mean(0,dtype=float)
        x=unit(bank[:,0]-mu[0])
        q=unit(test[:,1]-mu[1])
        c=unit(x.reshape(8,3,-1).mean(1))
        sim=q@x.T
        vote=np.eye(8)[ref_labels[sim.argsort(1)[:,-3:]]].sum(1)
        vote[np.ptp(sim,axis=1)<1e-10]=0
        top3.append(vote)
        centroids.append(q@c.T)
        orient.append(c)
        valid=np.arange(96)%3==0
        same=(test_labels[:,None]==ref_labels)
        length=valid[:,None]==(np.arange(24)%3==0)
        def masked(mask):
            return (sim*mask).sum(1)/mask.sum(1)
        relations.append(masked(same&length)-masked(~same&length))
    directions=np.mean([np.sum(orient[i]*orient[j],1)for i,j in [(0,1),(1,2),(2,0)]],0)
    return dict(probe=report(np.stack(centroids)),nearest=report(np.stack(top3)),
                direction=directions.tolist(),separation=ci(np.mean(relations,0))),hit(np.mean(centroids,0))
def geometry(tag):
    tr=B/(tag[0]+'t');te=B/tag[0]
    lexical=spelling(tag)
    scores={'spell':report(lexical)}
    control=hit(lexical.mean(0))
    embed=None
    for k in levels:
        a,b=[np.load(d/f'f{k}.npy').reshape(n,2,6,-1)for d,n in [(tr,72),(te,96)]]
        for name,sl in [('name',slice(0,1)),('suffix',slice(2,6))]:
            metrics,correct=compare(a[:,:,sl].reshape(3,24,2,-1),b[:,:,sl].reshape(96,2,-1))
            if k==0 and name=='name':embed=correct
            metrics.update(vsSpell=ci(correct-control),vsEmbed=ci(correct-embed))
            scores[name+str(k)]=metrics
            print(tag,name,k,round(float(metrics['probe']['vote'][0]),3),round(float(metrics['nearest']['vote'][0]),3),
                  np.round(metrics['separation'],3),round(float(np.mean(metrics['direction'])),3))
    a,b=[np.load(d/'last.npy',mmap_mode='r')for d in [tr,te]]
    scores['curve']=[]
    for k in range(41):
        result,_=compare(a[k].reshape(3,24,2,-1),b[k].reshape(96,2,-1))
        scores['curve'].append(result)
    write(B/f'{tag}_geometry.json',scores)
if __name__=='__main__':
    for tag in sys.argv[1:]or models:geometry(tag)
