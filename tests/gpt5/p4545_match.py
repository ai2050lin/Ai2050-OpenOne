"""Match a distinct, congeneric same-reference substitute for the donor. Never supply a reference to the model."""
from p4545_base import *
DESIGN=dict(SCOPE45,match='Labels only construct a negative control, never route target. Match a different third species with same genus and reference color as intended donor, same order and register, exact length as both names in this arm. Prefer equal initial shared prefix length with receiver, equal terminal match status, minimum distance on log(1+panel token frequency), then preintervention top-minus-second color margin. Minimize sum of prefix and terminal mismatches (penalty 100 each), frequency absolute difference and margin absolute difference. Require exact prefix and terminal match status in strict diagnostics and both orders same third plant where evaluating order stability. No available control uses original W for technical replay only. Same species, order controls and eligibility identified before new GPU. No actual training-corpus frequencies.')
def run(d,store):
    X,ix,u,j,ids,start,end,tok,before,same=roster45()
    meta0=X['meta'];sp=meta0['subject'][ix];gen=meta0['genus'][ix];color=meta0['gold'][ix]
    reg=meta0['register'][ix];order=meta0['order'][ix]
    span=(np.arange(64)>=start[:,None])&(np.arange(64)<=end[:,None])
    unique=np.unique(ix,return_index=True)[1]
    freq=np.log1p(np.bincount(tok[unique][span[unique]],minlength=tok.max()+1))
    proxy=(freq[tok]*span).sum(1)/span.sum(1)
    sort=np.sort(X['L'][ix,0],axis=1);gap=sort[:,-1]-sort[:,-2]
    peer=np.arange(len(j))^1;wrong=peer.copy();strict=np.zeros(len(j),bool)
    rows=[];pref=before.argmax(1)-start
    for r,q in enumerate(peer):
        ok=unique[(gen[unique]==gen[q])&(sp[unique]!=sp[q])&(sp[unique]!=sp[r])&(color[unique]==color[q])&
                  (reg[unique]==reg[q])&(order[unique]==order[q])&(start[unique]==start[q])&(end[unique]==end[q])]
        if not len(ok):continue
        change=tok[ok]!=tok[r]
        valid=(change&(np.arange(64)<end[q])).any(1)
        if not valid.any():continue
        opts=ok[valid];p=change[valid].argmax(1)-start[q]
        delta=np.abs(p-pref[r]);opposite=(tok[opts,end[q]]==tok[r,end[q]])!=same[r]
        priority=100*(delta+opposite)+abs(proxy[opts]-proxy[q])+abs(gap[opts]-gap[q])
        pick=int(priority.argmin());idx=opts[pick]
        strict[r]=delta[pick]==0 and not opposite[pick];wrong[r]=idx
        rows.append(dict(row=r,qid=ids[r],donor=ids[q],control=ids[idx],strict=int(strict[r]),pref=pref[r],
                         controlPref=p[pick],freqGap=proxy[idx]-proxy[q],marginGap=gap[idx]-gap[q]))
    ok=wrong!=peer;stable=ok&(sp[wrong]==sp[wrong[np.arange(len(j))^2]])
    check41(d,'matches.csv',rows,store)
    pack(d,'match.npz',dict(wrong=wrong,ok=ok,stable=stable,strict=strict,gap=gap,frequency=proxy,pref=pref),store)
    print('valid, strict, same both orders',ok.sum(),strict.sum(),stable.sum())
if __name__=='__main__':
    calc(protocol('match',DESIGN,['match'],['panel']),run)
