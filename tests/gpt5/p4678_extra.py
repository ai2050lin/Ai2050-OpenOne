"""Exploratory paired checks, not training labels for the predictor."""
from p4678_metrics import *


def analyze(tag):
    d=B/tag[0]
    z=grid(np.load(d/'scores.npy'))
    a={k:grid(v) for k,v in np.load(d/'arms.npz').items()}
    v=np.load(d/'site.npz')
    pred=np.load(d/'pred.npz')
    out={}
    def response(key):
        return indiv(col(a[key]-z))[:,S]
    # Compare standardized response across names and orders with the other item in the pair.
    T=response('111')
    out['other_name']=stat(cosine(T,T[ii^1]))
    out['wrong_name']=stat(cosine(T,T[ii^3]))
    out['alias_advantage']=stat(cosine(T,T[ii^1])-cosine(T,T[ii^3]))
    out['order']=stat(cosine(T[:,:2],T[:,2:]))
    out['order_advantage']=stat(cosine(T[:,:2],T[:,2:])-cosine(T[:,:2],T[ii^2,2:]))
    G,U0=map(lambda k:grid(v[k])[:,S],['common_gate','common_up'])
    g=grid(v['gate1'])[:,S]-G
    u=grid(v['up1'])[:,S]-U0
    prod=indiv((G+g)*(U0+u)-G*U0)
    out['energy_64']={k:stat(indiv(x)*prod,den=prod**2) for k,x in dict(gate=g*U0,up=G*u,joint=g*u).items()}
    out['example_64']={k:float(v[k][12,0]) for k in ('common_gate','common_up','gate1','up1')}
    out['id']=read(U/(tag[0]+'t')/'groups.json')['direct']['common'][0]
    # Reliability of pair order independent of global offsets.
    for k,v in pred.items():
        x=grid(v)[:,:,0]
        out[k]=dict(pair=stat(x[:,4::2]>x[:,5::2]),all_four=stat(((x[:,4:]*np.array([1,-1]*2))>0).all(1)),
                 by_slot=(x>0).mean(0).tolist(),near_far_gap=stat((x[:,4]-x[:,5])-(x[:,6]-x[:,7])))
    # Operational endpoint. Cross name identities remain a diagnostic, not causal proof.
    good=((z.argmax(2)==gold)[:,S].all(1)&valid)
    out['controls']=dict(n=int(good.sum()))
    for k in ('oracle','predict','opposite','noise','cut','partial','sham','common','common_old','random','restored'):
        hit=a[k][:,S].argmax(2)
        out['controls'][k]=dict(orig=int((hit==gold[:,S])[good].sum()),
              switch=int((hit==gold[:,swap][:,S])[good].sum()),
              both=int((hit==gold[:,swap][:,S])[good].all(1).sum()),
              protected=int((hit==gold[:,S])[~valid].sum()))
    # Cross-order contrasts on held-out effects.
    out['correct_vs_noise']=stat(((a['predict'][:,S].argmax(2)==gold[:,swap][:,S]).astype(float)-
                    (a['noise'][:,S].argmax(2)==gold[:,swap][:,S])),valid)
    out['penalty_vs_random']=stat((signal(a['random'])-signal(a['common']))[:,2:],valid)
    out['attention_vs_restore']=stat((signal(a['partial'])-signal(a['cut']))[:,2:],valid)
    out['fixed_boundary_change']=stat((risk(a['111'])-risk(z))[:,4::2],valid)
    write(B/f'{tag}_extra.json',out)
    print(tag,out['id'],out['example_64'],out['energy_64'])


if __name__=="__main__":
    for tag in sys.argv[1:] or models:
        analyze(tag)

