"""Exploratory controls after seeing Qwen. Compare actual winners, not just total hits."""
from p4686_metrics import *
def compute(tag):
    doc=read(B/f'{tag}_test.json')
    src=np.array([a['source']for a in doc])
    dst=np.array([a['goal']for a in doc])
    mask=src!=dst
    n=np.array([len(r['ids']) for r in doc[::8]])[mask[::8]]
    sameLength=n[:,None]==n
    sameColor=src[::8][mask[::8],None]==src[::8][mask[::8]]
    root=B/tag[0]
    train=B/(tag[0]+'t')
    data=dict(np.load(root/'arms.npz'))
    answer=data['base'].argmax(1)
    output={}
    for k in levels:
        def get(name):return data[f'{k}_{name}'][mask]
        full=get('full')
        output[k]={}
        for arm in ['C','raw','individual','E']:
            w=get(arm).argmax(1)
            ref=full.argmax(1)
            shifted=w!=ref
            a=score(get(arm),src[mask],dst[mask])
            b=score(full,src[mask],dst[mask])
            output[k][arm]=dict(sameFull=int((w==ref).sum()),sameOriginal=int((w==answer[mask]).sum()),
                gained=int((shifted&(w==dst[mask])).sum()),lost=int((shifted&(ref==dst[mask])).sum()),
                mae=float(abs(a['margin']-b['margin']).mean()))
        h=np.load(root/f'h{k}.npy').astype(float)-np.load(root/'h0.npy').astype(float)
        residual=(h[1::2]-h[::2]-np.tile(np.load(train/f'common{k}.npy')[::2],(48,1,1)))
        r=residual.reshape(48,4,-1)[mask[::8]]
        sim=normalize(r[:,0])@normalize(r[:,1]).T
        for key,allowed in [('sameLength',sameLength),('sameOuter',sameColor),('sameBoth',sameLength&sameColor)]:
            eligible=allowed.sum(1)>1
            guess=np.where(allowed,sim,-np.inf).argmax(1)
            output[k][key]=[int(((guess==np.arange(35))&eligible).sum()),int(eligible.sum()),float((1/allowed.sum(1))[eligible].sum())]
    print(tag,output[14],flush=True)
    write(B/f'{tag}_specificity.json',output)
if __name__=='__main__':
    for tag in sys.argv[1:]:compute(tag)
