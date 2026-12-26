from p4642_score import *
def main():
    check_write(A,1<<24);q,h=[np.load(A/(k+'.npz'))for k in ('qwen','glm')]
    r=[z for z in read(A/'panel.json')if not z['train']]
    both=q['good']&h['good'];fam=q['f'];assert (fam==h['f']).all()
    same=((q['n']==h['n'])&(q['k']==h['k'])).reshape(-1,2).all(1)
    out=dict(n=int(both.sum()),families=len(set(fam[both])),same=int(same.sum()))
    masks=read(A/'anchor_pred.json')
    common=np.array([v['clean'] and u['clean'] for v,u in zip(masks['glm'],masks['qwen'])])
    for tag,x in [('qwen',q),('glm',h)]:
        rec={};d=valid42(tag[0]+'map1')
        y=np.load(d/'y.npy').astype(float)
        pred=read(A/'c_lock.json')['pred'][tag]
        if tag=='glm':assert read(A/'calibration.json')['time']<read(d/'opened.json')['time']
        for name,u in dict(qualified=both,identicalLayout=same,strict=both&same).items():
            rec[name]=dict(n=int(sum(u)),families=len(set(fam[u])),ci=[ci0(fam[u],v)for v in x['align'][u].T],negative=cnt(x['align'][u]<0))
        end=y[:,1]-y[:,0];r0=y[:,0].argmax(1);rt=y[:,4].argmax(1);flip=r0!=rt
        a=masks[tag];clean=np.array([v['clean']for v in a])
        for label,u in dict(clean=clean,common=common,qualifiedCommon=common&both.repeat(2)).items():
            perf={};truth=(centre(end)*centre(y[:,4]-y[:,0])).sum(1)>=0
            for k in list(pred[0])+['majority','positive','last','first']:
                sign=np.array([v[k] if k in v else w['pred']['end'][k]for v,w in zip(pred,a)])
                new=(y[:,0]+(2*sign-1)[:,None]*end).argmax(1)
                perf[k]=dict(sign=int(sum((truth==sign)&u)),hit=int(sum(flip&u&(new==rt))),fp=int(sum(~flip&u&(new!=rt))))
            rec[label]=dict(n=int(u.sum()),flips=int(sum(flip&u)),results=perf)
        out[tag]=rec
    write(A/'cross.json',out)
    print(out['n'],out['families'],out['glm']['clean'])
if __name__=='__main__':main()
