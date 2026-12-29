from p4700_score import *
def measure(tag):
    out=R/('relay_'+tag[0])
    for file,digest in read(out/'done.json').items():assert sha(out/file)==digest
    assert read(out/'audit.json')['relaySeal']==sha(R/'relay_seal.json')
    v=np.load(out/'arms.npz')
    x=center(v['base']);t=x[np.arange(len(x))^4]
    diff=t-x
    den=accum(sq(diff))
    good=win(t)!=win(x)
    results={}
    for k in v.files:
        change=center(v[k])-x
        p=accum(dot(change,diff))/den
        rec=1-accum(sq(change-diff))/den
        results[k]=dict(p=ci(p),R=ci(rec),hit=int(((win(v[k])==win(t))&good).sum()))
    def gain(left,right):
        return ci(accum(dot(center(v[left])-center(v[right]),diff))/den)
    interaction=ci(accum(dot(center(v['cache'])-center(v['relay'])-center(v['cue'])+x,diff))/den)
    doc=dict(effects=results,changes=int(good.sum()),control=gain('sameWord','sameRole'),relayVsCue=gain('relay','cue'),interaction=interaction)
    write(R/f'{tag}_relay.json',doc)
    print(tag,[(k,round(e['p'][0],4),round(e['R'][0],4))for k,e in results.items()],doc['control'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:measure(tag)
