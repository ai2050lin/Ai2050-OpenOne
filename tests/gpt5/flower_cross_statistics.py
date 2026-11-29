"""Within-quartet frame effects and prospective forecasts from the two already known frames."""
from collections import Counter,defaultdict
import numpy as np
from flower_rectangle_qwen import measure
from flower_rectangle_material import STAGES
from flower_species_pair import CUE

SHAPES=('genus','epithet','mixed','flat','diagonal','unformatted')
PREDICTORS=('global','frame','family','family_frame','external','external_frame')
def has_cue(text):
    return any(CUE.match(word.lower()) or word.lower().startswith(('coccin','punice','sanguin','atropurpur','caesi','argent','auranti','croce','ferrugin')) for word in text.split())

def features(q):
    cells=q['cells'];a,b,c,d=cells
    tv=lambda v,w:float(np.abs(np.array(v)-np.array(w)).sum()/2)
    return [tv(a['distribution']['genus'],c['distribution']['genus']),tv(a['distribution']['epithet'],b['distribution']['epithet']),
            abs(a['g_zipf']-c['g_zipf']),abs(a['e_zipf']-b['e_zipf']),a['g_tokens'],a['e_tokens'],float(any(has_cue(x['name']) for x in cells))]

def quartets(records):
    d=defaultdict(list)
    for r in records:d[r['family_id'],r['frame']].append(r)
    return {k:measure(rs) for k,rs in d.items()}

def normalize(v):
    v=np.maximum(.005,v);return v/v.sum()

def forecast(panel,old):
    """All probabilities are set before missing cells are opened. External predictions leave the target family out."""
    ids=[q['id'] for q in panel];z=np.array([features(q) for q in panel]);oldq=quartets(old)
    outcomes=np.zeros((len(ids),6,len(SHAPES)));known=np.zeros((len(ids),6),bool)
    for (family,frame),g in oldq.items():
        i=ids.index(family);outcomes[i,frame,SHAPES.index(g['shape'])]=1;known[i,frame]=True
    assert (known.sum(1)==2).all() and (known.sum(0)==24).all()
    table=[]
    for i,family in enumerate(ids):
        other=np.arange(len(ids))!=i;target=outcomes[other].sum(1)/2
        global_p=(outcomes[other].sum((0,1))+.5)/(2*sum(other)+.5*len(SHAPES))
        fam=(outcomes[i].sum(0)+2*global_p)/4
        train=z[other];mean=train.mean(0);std=train.std(0);std[std<1e-8]=1
        x=(train-mean)/std;beta=np.linalg.solve(x.T@x+12*np.eye(x.shape[1]),x.T@(target-target.mean(0)))
        external=normalize(target.mean(0)+((z[i]-mean)/std)@beta)
        for f in range(6):
            if known[i,f]:continue
            mask=known[:,f]&other
            # Each frame and its paired wording were originally seen by the same other families.
            effect=.75*(outcomes[mask,f].mean(0)-outcomes[mask].sum(1).mean(0)/2)
            ps=[global_p,normalize(global_p+effect),fam,normalize(fam+effect),external,normalize(external+effect)]
            table.append(dict(family=family,frame=f,probs={k:v.tolist() for k,v in zip(PREDICTORS,ps)}))
    assert len(table)==288
    return table

def analyze(panel,records,pred):
    groups=quartets(records);names=[q['id'] for q in panel];stages=np.array([STAGES.index(q['stage']) for q in panel]);n=len(panel)
    assert len(groups)==n*6 and len(records)==n*24
    out=[groups[k] for k in sorted(groups)]
    mats={k:np.array([[groups[x,f][k] for f in range(6)] for x in names]) for k in ('delta_switch','delta_tv','truth_hits','switch_g','switch_e','white_yellow','formatted')}
    for label in SHAPES:mats[label]=np.array([[float(groups[x,f]['shape']==label) for f in range(6)] for x in names])
    rng=np.random.default_rng(3153);indices=[np.flatnonzero(stages==i) for i in range(3)]
    boot=[ix[rng.integers(len(ix),size=(12000,len(ix)))] for ix in indices];draw=np.concatenate(boot,axis=1)
    def intervals(value,replicates):return dict(mean=float(value),ci99=np.quantile(replicates,[.005,.995]).tolist())
    def avg(v):return intervals(v.mean(),v[draw].mean(1))
    decomposition={};matrix={};variance={}
    for k,a in mats.items():
        C,R=indices[1],indices[2];bc,br=boot[1],boot[2]
        def contrast(x,y):
            at=lambda arr,f:a[arr,f].mean(-1)
            legacy=at(x,3)-at(y,5);frame=((at(x,3)-at(x,5))+(at(y,3)-at(y,5)))/2
            cohort=((at(x,3)-at(y,3))+(at(x,5)-at(y,5)))/2
            interaction=(at(x,3)-at(x,5))-(at(y,3)-at(y,5))
            assert np.allclose(legacy,frame+cohort)
            return legacy,frame,cohort,interaction,frame-cohort
        vals=contrast(C,R);dist=contrast(bc,br)
        ds={k:intervals(v,d) for k,v,d in zip(('legacy','wording','cohort','interaction','wording_minus_cohort'),vals,dist)}
        decomposition[k]=ds;matrix[k]=[a[ix].mean(0).tolist() for ix in indices]
        mu=a.mean();s1=float(6*np.square(a.mean(1)-mu).sum());s2=float(n*np.square(a.mean(0)-mu).sum())
        rem=float(np.square(a-a.mean(1,keepdims=True)-a.mean(0,keepdims=True)+mu).sum());total=s1+s2+rem
        variance[k]=dict(family=s1/total,frame=s2/total,residual=rem/total) if total else None
    predmap={(q['family'],q['frame']):q['probs'] for q in pred};loss={};binary={};one=np.eye(len(SHAPES))
    for method in PREDICTORS:
        scores=[];separate=[]
        for family in names:
            ll=[];bs=[]
            for f in range(6):
                if (family,f) not in predmap:continue
                target=one[SHAPES.index(groups[family,f]['shape'])];v=np.asarray(predmap[family,f][method]);sq=(v-target)**2
                ll.append(sq.sum());bs.append(sq)
            assert len(ll)==4;scores.append(np.mean(ll));separate.append(np.mean(bs,axis=0))
        loss[method]=np.array(scores);binary[method]=np.mean(separate,axis=0).tolist()
    contrasts={}
    for m,controls in [('frame',['global']),('family',['global']),('family_frame',['global','family','frame']),('external',['global']),('external_frame',['global','frame','external'])]:
        for c in controls:contrasts[m+'_'+c]=avg(loss[c]-loss[m])
    cue=np.array([any(has_cue(x['name']) for x in q['cells']) for q in panel]);strata={}
    for label,ix in [('cue',cue),('no_cue',~cue)]:
        strata[label]=dict(n=int(ix.sum()),pure=mats['genus'][ix].mean(0).tolist() if ix.any() else [],accuracy=mats['truth_hits'][ix].mean(0).tolist() if ix.any() else [])
    for grade in ('one source','corroborated'):
        rr=[r for r in records if r['grade']==grade]
        strata[grade]=dict(species=len({r['noun'] for r in rr}),accuracy=[float(np.mean([r['word']==r['expected'] for r in rr if r['frame']==f])) for f in range(6)])
    d=decomposition['genus']['wording_minus_cohort']
    leader='wording' if d['mean']>.05 and d['ci99'][0]>0 else ('cohort' if d['mean']<-.05 and d['ci99'][1]<0 else 'unresolved')
    passes=lambda k:contrasts[k]['mean']>=.02 and contrasts[k]['ci99'][0]>0
    return dict(questions=len(records),families=n,classes=SHAPES,forecasts=len(pred),matrix=matrix,decomposition=decomposition,
                variance=variance,legacy_primary=leader,loss={k:avg(v) for k,v in loss.items()},binary_loss=binary,contrasts=contrasts,
                known_family_gate=passes('family_frame_global') and passes('family_frame_frame'),
                unseen_family_gate=passes('external_global'),strata=strata,actual_word_by_frame=[dict(Counter(r['word'] for r in records if r['frame']==f)) for f in range(6)]),out
