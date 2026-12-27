"""Post hoc filters on the fixed alias panel, with explicit disjoint token and qualification criteria."""
from p4687_joint import *
def compute(tag,pair):
    rows=read(B/f'{tag}_test.json')
    z=dict(np.load(B/tag[0]/'arms.npz'))
    idx=z['rec']
    start=2 if tag=='qwen' else 4
    def token(j):
        return set(rows[j]['ids'][start:-(9 if rows[j]['frame']==0 else 12)])
    def delta(key):return centered(z[key+'1']-z[key+'0'])
    def distance(key):
        keep=np.array([[c not in [rows[i]['source'],rows[i]['goal']]for c in range(11)]for i in idx])
        x=delta(key)-delta('000')
        x-=(x*keep).sum(1,keepdims=True)/keep.sum(1,keepdims=True)
        return np.sqrt((x*x*keep).sum(1)/keep.sum(1))
    foil=np.array([rows[j]['color']for j in idx])
    mask=np.array([rows[j]['kind']=='A' and rows[j]['matched']['color'] for j in idx])
    disjoint=mask&np.array([not token(j)&(token(j+4)|token(k))for j,k in zip(idx,foil)])
    diff=np.array([rows[j]['source']!=rows[j]['goal']for j in idx])
    output={}
    for label,m in dict(twoKnown=mask&pair[idx]&pair[idx+4],twoDifferent=mask&pair[idx]&pair[idx+4]&diff,
                         threeDifferent=mask&pair[idx]&pair[idx+4]&pair[foil]&diff,disjoint=disjoint,
                         disjointDiff=disjoint&diff,allQualified=diff&pair[idx],extra=idx>=576).items():
        hit=z['natural'][idx^1].argmax(1)==z['0001'].argmax(1)
        item=dict(n=int(sum(m)),hits=int(sum(hit&m)),objects=[rows[j]['name']for j in np.unique(idx[m]//12)*12],
                  rows=idx[m].tolist())
        if label not in ('allQualified','extra'):
            for suffix in ['0','1']:
                item[suffix]=boot(distance('color'+suffix)-distance('alias'+suffix),m)
        output[label]=item
    return output
if __name__=='__main__':
    _,joint=table(False)
    for tag in models:
        result=compute(tag,joint)
        print(tag,[(k,len(v['objects']),v['n'],v.get('1'))for k,v in result.items()])
        write(B/f'{tag}_identity.json',result)
