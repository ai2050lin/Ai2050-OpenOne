"""Outcome diagnostics. All subtractions match the direct name-value condition."""
from p4691_score import *
def evaluate(tag):
    folder=B/(tag[0]+'m')
    z=dict(np.load(folder/'cross.npz'))
    orig=dict(np.load(B/tag[0]/'arms.npz'))
    def get(mode,key):
        if not key:return center(z[mode]).reshape(1,96,2,11)
        if mode=='open'and key in ['noC','noD','neither']:
            raw=[orig[f'14_{i}_{key}']for i in range(3)]
        else:raw=[z[f'{mode}14_{i}_{key}']for i in range(3)]
        return center(np.stack(raw)).reshape(3,96,2,11)
    def aggregate(v):
        single=v.mean((0,2))
        return dict(value=ci(single),byClass=ci(single,test_labels),packs=v.mean((1,2)).tolist())
    base=get('open','')
    stats={}
    for mode in ['open','off']:
        intact=get(mode,'')
        d={};errors={}
        for arm in ['','neither','noC','noD','ownC','ownD','angleC','angleD']:
            value=get(mode,arm)
            errors[arm]=((intact-value)**2).mean(-1)
            d[arm or 'intact']=dict(risk=aggregate(errors[arm]),
                matches=aggregate((value.argmax(-1)==base.argmax(-1)).astype(float)),
                drift=aggregate(((value-base)**2).mean(-1)))
        for part in ['C','D']:
            d[part+'gain']=aggregate(errors['angle'+part]-errors['own'+part])
        d['interaction']=aggregate(((intact-get(mode,'noC')-get(mode,'noD')+get(mode,'neither'))**2).mean(-1))
        stats[mode]=d
        print(tag,mode,'angle advantage',*[np.round(d[k+'gain']['value'],5)for k in ['C','D']])
        for key in ['intact','neither','noC','noD','ownC','ownD','angleC','angleD']:
            print(key,*(round(float(d[key][s]['value'][0]),5)for s in ['risk','matches','drift']))
    stats['jointLoss']=aggregate(((get('off','neither')-base)**2).mean(-1)-((get('open','neither')-base)**2).mean(-1))
    stats['combinedInteraction']=aggregate(((get('off','neither')-get('open','neither')-get('off','')+base)**2).mean(-1))
    write(B/f'{tag}_cross.json',stats)
if __name__=='__main__':
    for tag in sys.argv[1:]or models:evaluate(tag)
