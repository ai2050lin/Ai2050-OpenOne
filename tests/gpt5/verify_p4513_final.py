"""Same-node secondary checks for natural flower labels and paired response geometry."""
from verify_p4513_reliability import *
def finish():
    q=check13();verify_new(q);p=read(EX/'offline_plan.json');d=EX/'local';ix=read(d/'index.json')
    need(p['spec']==rel_spec() and p['code']==file_sha(HERE/'verify_p4513_reliability.py') and
         ix['files']==src.inventory(d) and ix['plan']==digest(p)==file_sha(EX/'offline_plan.json'),'specificity')
    tr0=read(d/'conclusion.json');direct={}
    lookup={t:k for k,row in enumerate(q['design']['choices']) for t in row}
    f=fam(q);ref=np.array([r['gold'] for r in testrows(q)[:680:2] if r['field']=='flower'])
    need(ref.shape==(170,) and np.array_equal(ref[::2],ref[1::2]),'truth')
    raw=[np.load(root/'scores.npz')['native'][:,0,0] for root in [D13,FD13]]
    y=np.concatenate(raw).reshape(3,85,2,2,2,16)[:,:,0].reshape(3,170,2,16)
    full=np.array([lookup.get(int(t[11]),-1) if t[13]>t[14] else -1 for t in y.reshape(-1,16)]).reshape(3,170,2)
    native=np.array([np.argmax(t[:11]) if sorted(t[:11])[-2]<max(t[:11]) else -1 for t in y.reshape(-1,16)]).reshape(3,170,2)
    colors=q['design']['colors'];white=colors.index('white')
    for tag,z in [('group',native),('full',full)]:
        good=(z==ref[None,:,None]);n=tr0['natural'][tag]
        strict=good.sum((0,2))==6
        need(int(strict.sum())==n['species'] and int((strict[::2]&strict[1::2]).sum())==n['both'] and
           good.sum((1,2)).tolist()==n['count'],'counts')
        def bygen(x):return x.reshape(85,2).sum(1)
        def paired(a,b0):return ratio(bygen(a.astype(float)-b0),np.full(85,2),f)
        direct[tag]=dict(stable=int(strict.sum()),strictByColor={colors[i]:[int(strict[ref==i].sum()),int((ref==i).sum())] for i in np.unique(ref)},
            vsWhiteSix=paired(strict,ref==white),vsWhiteAvg=paired(good.mean((0,2)),ref==white),
            vsWhiteNew=paired(good[2].mean(1),ref==white),alwaysWhite=int((ref==white).sum()))
    item=dict(phase=4513,scope=SCOPE13,receipt=None,audit=AUD13,script=file_sha(Path(__file__)),
          reliability=file_sha(d/'index.json'),baseline=direct,
          caution='Constant white is a descriptive check of prevalence, selected post hoc. Its 6/6 wins are not evidence of item memory. Unseen wording with same plants, no population or fruit claim.')
    path=BASE13/'final.json'
    if not path.exists():save(path,item)
    need(read(path)==item,'verify')
    print(parent.now(),file_sha(path),direct)
if __name__=='__main__':finish()
