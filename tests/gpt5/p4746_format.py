"""Audit free first-token format and answer status, separately from forced choices."""
from p4746_score import *
def audit(tag):
    d=R/tag;m=np.load(d/'metrics.npz');s=np.load(d/'main.npz')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    t=s['tokens'][:,:,0];gold=np.array(vocab)[m['labels']]
    text={int(j):tok.decode([j],skip_special_tokens=False)for j in np.unique(t)}
    f=np.array([[text[int(j)] for j in a]for a in t]);base=np.char.lower(np.char.strip(f))
    correct=base==gold[None]
    seasons=np.isin(base,vocab[11:]);months=np.isin(base,'january february march april may june july august september october november december'.split())
    cols=np.isin(base,vocab[:11])
    both=correct[0].reshape(-1,2).all(1).repeat(2);dual=both&np.roll(both,424)&m['mask_season']
    rawboth=(t[0]==m['fullgold']).reshape(-1,2).all(1).repeat(2)
    rawdual=rawboth&np.roll(rawboth,424)&m['mask_season']
    zs={}
    for k,q in [('main',m['mask_main']),('flower',m['mask_flower']),('season',m['mask_season']),('dual',m['mask_dual']),('normalizedDual',dual),('exactDual',rawdual)]:
        zs[k]=dict(frequent=Counter(f[0,q].tolist()).most_common(10),color=int(cols[0,q].sum()),seasons=int(seasons[0,q].sum()),
                   months=int(months[0,q].sum()),normalized=behavior(correct,q),exact=behavior(t==m['fullgold'],q))
    result=dict(sets=zs,example=f[:,3751].tolist(),dual=np.where(dual)[0].tolist(),rawdual=np.where(rawdual)[0].tolist())
    write(R/f'{tag}_format.json',result)
    r=zs['season']
    print(tag,r['frequent'][:4],r['months'],r['seasons'],r['normalized']['correct'],r['exact']['correct'],len(result['dual']),len(result['rawdual']))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:audit(tag)
