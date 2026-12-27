"""Score donor-specific movement in the same signed margin under all arms."""
from p4692_panel import *
from p4690_stats import ci,mse,flips,center

def verify(stage):
    path=B/stage
    assert read(path/'plan.json')['seal']==sha(B/'seal.json')
    for fn,h in read(path/'done.json').items():assert sha(path/fn)==h,fn
    return path
def analyze(tag):
    folder=verify(tag[0]+'t')
    z=dict(np.load(folder/'arms.npz'))
    indices=np.load(folder/'rec.npy')
    rows=read(B/f'{tag}_known.json')
    assert np.array_equal(indices,[i for i,r in enumerate(rows)if i>=72 and r['complete']])
    orig=z['base'][indices]
    src=np.array([rows[i]['different']for i in indices])
    group=np.array([rows[i]['group']for i in indices])
    first=orig.argmax(1)
    other=z['base'][src].argmax(1)
    assert np.all(first!=other)
    seq=np.arange(len(src))
    def margin(x):
        return x[seq,other].astype(float)-x[seq,first]
    def summary(value):
        return dict(value=ci(value),byClass=ci(value,group),byDonor=ci(value,src))
    data=dict(n=len(indices),distinct=len(set(src.tolist())),states={},advantages={},interactions={},restored={})
    arms=['native','like','different','outside','control']
    def val(mode,state='full'):
        return z[mode+'_'+state]
    def diff(mode,state='full'):
        return margin(val(mode,state))-margin(val('native',state))
    for mode in arms+['rawLike','rawDifferent','rawOutside']:
        y=val(mode)
        data['states'][mode]=dict(movement=summary(diff(mode)),changed=int((y.argmax(1)!=first).sum()),
              toDonor=int((y.argmax(1)==other).sum()),risk=summary(mse(center(y)-center(orig))))
        print(tag,mode,np.round(ci(diff(mode)),3),data['states'][mode]['changed'],data['states'][mode]['toDonor'])
        if mode not in arms:continue
        def risk(state):
            return mse(center(val(mode,state))-center(y))
        data['restored'][mode]={}
        for letter in 'CD':
            a,b=risk('no'+letter),risk('rescue'+letter)
            data['restored'][mode][letter]=dict(remove=summary(a),rescue=summary(b),gain=summary(a-b))
        data['restored'][mode]['joint']=summary(risk('both'))
    for mode in ['like','outside','control']:
        data['advantages'][mode]=summary(diff('different')-diff(mode))
        print('vs',mode,np.round(data['advantages'][mode]['value'],3))
    for state in ['noC','noD','both','rescueC','rescueD']:
        contrast=diff('different',state)-diff('different')
        interaction=center(val('different',state))-center(val('native',state))-center(val('different'))+center(orig)
        data['interactions'][state]=dict(shift=summary(contrast),power=summary(mse(interaction)),
            amount=summary(diff('different',state)))
        print(state,np.round(ci(contrast),3))
    j=indices.tolist().index(84)
    data['case']=dict(row=rows[84],donors={key:rows[rows[84][key]]for key in ['like','different','outside']},
                      target=colors[first[j]],competitor=colors[other[j]],values={name:v[j].tolist() for name,v in z.items() if len(v)==len(indices)})
    write(B/f'{tag}_effect.json',data)
if __name__=='__main__':analyze(sys.argv[1])
