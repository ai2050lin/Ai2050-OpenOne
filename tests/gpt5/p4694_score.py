"""Assess sealed forecasts and group-level uncertainty. Post-hoc scoring never feeds forward."""
from p4693_score import ci,assessment,win,gap,competition,error
from p4694_predict import *
def load(tag):
    folder=B/tag[0]
    old.verify(B/'seal.json')
    for fn,h in read(folder/'done.json').items():assert sha(folder/fn)==h
    lock=read(folder/'lock.json')
    assert lock['source']==sha(train/'final.json') and lock['digest']==sha(folder/'forecast.npz')
    assert lock['code']==sha(ROOT/'tests/gpt5/p4694_predict.py')
    for l,h in lock['features'].items():assert sha(folder/f'f{l}.npy')==h
    log=(folder/'progress.log').read_text()
    assert log.index(' B13 ')<log.index(' locked ')<log.index(' B14 ')
    return (read(B/f'{tag}.json'),*[dict(np.load(folder/(key+'.npz')))for key in ['arms','forecast','layers']])
def dot(x,y):
    return (x*y).sum(-1)
def cosine(x,y):
    return dot(unit(x),unit(y))
def measure(real,pred,group):
    return dict(mae=ci(error(real,pred),group),true=ci(error(real,0),group),amp=ci(error(pred,0),group),
        gain=ci(error(real,0)-error(real,pred),group),cos=ci(cosine(real,pred),group))
def score(tag):
    doc,z,p,layers=load(tag)
    y=center(z['base'])
    u=center(z['dynamic'])
    i,j=np.array(doc['edges']).T
    g=i//8
    idx=cells(len(y)//4)
    c=contrast(u,idx)
    assert np.max(abs(contrast(p['add'],idx)))<1e-9
    assert np.allclose(c,contrast(split(u),idx))
    assert np.allclose(p['four'],contrast(p['interaction'],idx))
    parts={}
    for name in ['kernel','four']:
        parts[name]=measure(c,p[name],g[idx[:,0]])
    for name in ['mean','h0','h4','h8','h14','natural']:
        parts[name]=dict(mae=ci(error(y,p[name]),np.arange(len(y))//8),hit=int(sum(win(y)==win(p[name]))),
             gap=ci(abs(gap(y)-gap(p[name])),np.arange(len(y))//8))
    weak=gap(y[j])<=1
    pred=gap(p['donor'])<=1
    parts['qualification']=[int(np.sum(mask))//3 for mask in (weak,weak&pred,~weak&pred)]
    for key,mask in [('all',g>=0),('low',weak),('mid',~weak&(gap(y[j])<=3)),('high',gap(y[j])>3),('estimatedLow',pred),('frame0',i%8<4),('frame1',i%8>=4)]:
        w=competition(win(y[i][mask]),win(y[j][mask]),win(u[mask]))
        data={'counts':w}
        for name in ['donor','add','joint']:
            a=assessment(y[i],y[j],u,p['natural'][i],p['donor'],p[name],mask)
            a['mae']=ci(error(u,p[name])[mask],g[mask])
            data[name]=a
        data['vsAdd']=ci((error(u,p['add'])-error(u,p['joint']))[mask],g[mask])
        data['interaction']=measure(split(u)[mask],p['interaction'][mask],g[mask])
        # Diagnostic ceilings only.
        for name,values in [('actualAdd',u-split(u)),('actualAddPredI',u-split(u)+p['interaction']),('actualI',p['add']+split(u))]:
            data[name]=assessment(y[i],y[j],u,y[i],y[j],values,mask)
        parts[key]=data
    prev=np.load(train/tag[0]/'arms.npz')
    prevc=contrast(center(prev['dynamic']),cells(len(prev['base'])//4))
    for name,cc in [('old',prevc),('new',c)]:
        x=cc.reshape(-1,2,6,11)
        parts[name]=dict(amplitude=ci(abs(margins(cc)).mean(1),np.arange(len(cc))//12),
            cos=ci(cosine(x[:,0],x[:,1]).mean(1)))
    write(B/f'{tag}_score.json',parts)
    print(tag,parts['four'],parts['kernel'],parts['new'])
    for k in ['all','low','high']:
        data=parts[k]
        print(k,data['counts'],[(h,*[data[h][x]for x in ['changes','strict','thirdTP','thirdFP','thirdExact']])for h in ['donor','add','joint','actualAdd','actualAddPredI','actualI']])
if __name__=='__main__':score(sys.argv[1])
