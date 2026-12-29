"""Exploratory decomposition after opening Qwen. Neither mixed case is a blind forecast."""
from p4724_score import *
def diagnostics(tag):
    p=R/tag
    doc=read(R/f'{tag}.json')
    ds,sel=subsets(tag,doc);ok=sel['latin']
    truth=np.load(p/'test.npy').astype(float)[:,ok]
    pred=np.load(p/'forecast.npz')['h14'][:,ok]
    ix=[2,3,4,5]
    rows={}
    for q,(l,h)in enumerate(limits):
        t=truth[...,q,l:h];v=pred[...,q,l:h]
        base=t[0];hat=v[0];change=t[ix]-base;guess=v[ix]-hat
        margin=np.sort(base,-1)
        gap=margin[...,-1]-margin[...,-2]
        flipped=t[ix].argmax(-1)!=base.argmax(-1)
        def stats(b,d):
            out=(b+d).argmax(-1)
            test=out!=b.argmax(-1)
            return [int((test&flipped).sum()),int((test&~flipped).sum()),int((test&flipped&(out==t[ix].argmax(-1))).sum())]
        rows[str(q)]=dict(n=flipped.size,events=int(flipped.sum()),full=stats(hat,guess),known_start=stats(base,guess),known_effect=stats(hat,change),
                       joint=stats(base,change),small=int((gap<.5).sum()*len(ix)),small_flipped=int(((gap<.5)&flipped).sum()),
                       true_gap_median=float(np.median(gap)),pred_gap_median=float(np.median(np.sort(hat,-1)[...,-1]-np.sort(hat,-1)[...,-2])),
                       base_rms=float(np.sqrt(np.mean(center(base-hat)**2))),change_rms=float(np.sqrt(np.mean(center(change-guess)**2))))
    write(p/'boundary.json',rows)
    print(tag,rows)
if __name__=='__main__':
    for t in sys.argv[1:] or MODELS:diagnostics(t)
