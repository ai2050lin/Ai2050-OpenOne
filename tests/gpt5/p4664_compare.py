from p4664_analyze import *

words=read(B/'words.json')
def summary(tag):
    matches=read(B/'matches.json')
    d=B/(tag[0]+'x')
    check(d)
    z=np.load(d/'y.npy').astype(float)
    y=np.load(B/(tag[0]+'s')/'y.npy')
    group=np.array([words[m['i']]['group'] for m in matches])
    item=np.array([m['i']for m in matches])
    ids=np.array([[m['i'],*m['donors']] for m in matches]).T
    lang=np.array([m['lang']for m in matches])
    gold=np.array([a['gold'] for a in words])
    alt=np.array([m['alt'] for m in matches])
    target=gold[item]
    assert np.array_equal(gold[ids],np.stack([target,target,target,alt,alt]))
    for k in range(1,5):
        assert all((words[i]['group']==words[j]['group'])==(k%2==1) for i,j in zip(item,ids[k]))
    rows=np.arange(len(matches))
    delta=z[1:]-z[0]
    err=rms(marg(delta,target))
    gain=delta[:,rows,alt]-delta[:,rows,target]
    hit=y[lang,1,ids].argmax(-1)==gold[ids]
    assert (y[lang,0,ids].argmax(-1)==gold[ids]).all()
    joint=hit.copy()
    for name in ['qs','gs']:
        joint&=np.load(B/name/'y.npy')[lang,1,ids].argmax(-1)==gold[ids]
    assigned=np.array([words[i]['added'] for i in item])
    contrasts=dict(same_color=err[1]-err[0],different_color=err[3]-err[2],
                   interaction=(err[1]-err[0])-(err[3]-err[2]),
                   color_same_class=err[2]-err[0],color_other_class=err[3]-err[1],
                   donor_same_class=gain[2]-gain[0],donor_other_class=gain[3]-gain[1])
    report={}
    for key,ok in [('all',item>=0),('target_correct',hit[0]),('all_correct',hit.all(0)),('both_all',joint.all(0)),
                   ('en',lang==0),('zh',lang==1),('new',assigned)]:
        names=np.unique(item[ok])
        if not len(names):continue
        masks=(names[:,None]==item[None,:])&ok
        counts=masks/masks.sum(1,keepdims=True)
        wc=sample_weights(np.array([words[i]['group']for i in names]))
        def estimate(x):
            per=counts@x
            limits=np.percentile((wc@per)/wc.sum(1),[2.5,97.5])
            return [float(per.mean()),*limits.tolist()]
        report[key]=dict(n=len(names),rows=int(ok.sum()),groups=len(set(group[ok])),
                         rms=[estimate(v)[0]for v in err],gain=[estimate(v)[0]for v in gain],
                         comparisons={k:estimate(v)for k,v in contrasts.items()})
    write(B/(tag+'_comparison.json'),report)
    print(tag,report['all'])
    for k in ['both_all','new','en','zh']:
        if k in report:print(k,report[k]['n'],np.round(report[k]['rms'],3))
    with (B/(tag+'_cross.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow(['lang','target','class','donor','same_class','same_color','all_five_pass_both','rms','alt_minus_target_gain','winner'])
        for i,m in enumerate(matches):
            for k in range(4):
                w.writerow([lang[i],words[item[i]]['names'][lang[i]],group[i],words[ids[k+1,i]]['names'][lang[i]],k%2==0,k<2,
                            joint[:,i].all(),err[k,i],gain[k,i],z[k+1,i].argmax()])
if __name__=='__main__':
    for tag in ['qwen','glm']:summary(tag)
