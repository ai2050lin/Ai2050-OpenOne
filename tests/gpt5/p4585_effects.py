"""Blind position-independent replay audit. Contrast training, generalization and preservation."""
from p4585_measure import *
from p4585_lora import ARMS85
target=[0,1,3,4]
protect=[2,5,6,7,8,9,10,11]
def effects():
    tr=verify85('train1');ev=verify85('reload1')
    score=np.load(ev/'scores.npz')
    base=relative(np.repeat(score['base'][:,None],2,1));old=base.argmax(-1)
    doc=jsonread(MAT);sel=doc['selected']
    history=[np.load(tr/f'train{i}.npy') for i in range(3)]
    out={};export=[]
    adapter=t.load(tr/'adapter3.pt',map_location='cpu',weights_only=True)
    a=adapter['A'];b1=adapter['B']
    norm=(((a@a.transpose(1,2))*(b1.transpose(1,2)@b1)).sum((1,2))).sqrt().view(4,-1).numpy()
    for i,k in enumerate(ARMS85):
        arm=relative(score['arm'][i])
        up=margin(arm)-margin(base)
        ctrl=base.copy();ctrl[:,:,:,1]+=up[:,:,0:1]
        def metrics(logits):
            top=logits.argmax(-1);blue=top==1;diff=(top!=old)
            edited=blue[:,:,target].all(-1);kept=~diff[:,:,protect].any(-1)
            hits=edited&kept;both=hits.all(1)
            return dict(target=int(edited.sum()),allKept=int(kept.sum()),one=int(hits.sum()),both=int(both.sum()),
                blue=blue.sum((0,1)).tolist(),became=(blue&(old!=1)).sum((0,1)).tolist(),changes=diff.sum((0,1)).tolist(),
                changesTotal=int(diff[:,:,protect].sum()),worst=int(diff[:,:,protect].sum(-1).max()),
                pairCI=interval(both.astype(float),np.arange(len(both))) if both.any() else None,
                maxAbsProtectedMargin=float(np.max(abs((margin(logits)-margin(base))[:,:,protect]))))
        m=metrics(arm)
        v=out[k]=dict(actual=m,uniform=metrics(ctrl),dose=float(np.median(norm[i])),delta=up.mean((0,1)).tolist(),
            aliasGap=interval((up[:,:,3]-up[:,:,9]).mean(1),np.arange(len(up))),
            train=[float(margin(x[adapter['who'].numpy()//52==i]).mean())for x in history]+[float(margin(arm)[:,:,[0,3]if i%2 else [0]].mean())])
        print(k,'blue',m['blue'],'joint',m['target'],m['one'],m['both'],'damage',m['changesTotal'],'control',v['uniform']['changesTotal'],'norm',v['dose'],'margins',np.round(v['train'],3))
        for r,index in enumerate(sel):
            for side in [0,1]:
                pair=doc['examples'][index];z=pair[side];other=pair[side^1]
                export.append([k,r,side,z['id'],*z['names'],other['id'],*other['names'],*[HUES[int(vv)]for vv in arm[r,side].argmax(-1)],*up[r,side].tolist()])
    save(R85/'adaptation.json',out)
    with (R85/'edits.csv').open('w',encoding='utf8',newline='')as f:
        w=csv.writer(f);w.writerow(['method','pair','side','species','latin','alias','protect','otherLatin','otherAlias',*ROLES,*['delta_'+z for z in ROLES]]);w.writerows(export)
if __name__=='__main__':effects()
