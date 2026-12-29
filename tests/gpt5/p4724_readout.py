"""Post-hoc cross: keep prompts fixed, score each recorded response on both answer alphabets."""
from p4724_score import *
def analyze(tag):
    p=R/tag;doc=read(R/f'{tag}.json')
    ds,sel=subsets(tag,doc);y=np.load(p/'test.npy').astype(float)[:,sel['latin']]
    # condition x pair x format x prompt x scoring set
    sq=np.stack([(center(y[[1,2,4],...,l:h]-y[:1,...,l:h])**2).sum((2,5)) for l,h in limits],-1)
    n=y.shape[1]
    def estimate(w):
        s=(w@sq.transpose(1,0,2,3,4).reshape(n,-1)).reshape(-1,3,2,2,2)
        z=((s[:,1]-s[:,2])/s[:,0]).mean(1)
        prompt=(z[:,0]-z[:,1]).mean(-1)
        code=(z[:,:,0]-z[:,:,1]).mean(-1)
        return np.column_stack((z.reshape(-1,4),prompt,code))
    est=estimate(np.ones((1,n)))[0]
    ref=read(p/'interaction.json')
    assert abs(est[0]-est[3]-ref['interaction'][0])<1e-8
    full=np.stack([est,*np.quantile(estimate(weights(n)),[.025,.975],axis=0)],axis=1)
    write(p/'readout.json',dict(zip(['color_prompt_color_scores','color_prompt_season_scores','season_prompt_color_scores','season_prompt_season_scores','prompt','score_set'],full.tolist())))
    print(tag,(100*full).round(2))
if __name__=='__main__':
    for tag in MODELS:analyze(tag)
