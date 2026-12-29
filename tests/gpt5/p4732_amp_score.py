from p4732_score import *
def run(tag):
    d=R/'amp'/tag
    for path,h in read(d/'done.json').items():assert sha(d/path)==h
    rr=[r for r in read(R/f'{tag}.json')['rows']if r['split']=='new']
    lab=np.array([v['gold']for v in rr])
    L=np.load(d/'scores.npz')['logits'].astype(float)
    err=sq(center(L-L[0]))
    A=read(d/'arms.json')
    e={key:x for key,x in zip(A,err)}
    V=np.load(d/'norm.npz')
    same=lab==lab[V['donor']]
    out={'same':int(same.sum()),'naturalE':float(e['both'].mean()),'gain':{k:gain(v,e['both'])for k,v in e.items()}}
    for k in ['Active','wrong','mean','h14']:
        loss=e[k+'_'+k]-e[k+'_True']
        draws=np.random.default_rng(4732).integers(47,size=(10000,47))
        ci=np.quantile(loss.reshape(47,4).mean(1)[draws].mean(1),[.025/12,1-.025/12])
        out[k]=dict(ratio=float(np.median(V[k]/V['True'])),paired=[float(loss.mean()),*ci.tolist()],same=float(loss[same].mean()),diff=float(loss[~same].mean()))
    print(tag,out['same'],out['Active'],out['wrong'],{k:round(v,2)for k,v in out['gain'].items() if '_' in k})
    write(d/'report.json',out)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:run(tag)
