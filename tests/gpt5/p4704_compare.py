from p4704_charts import *
from p4704_predict import sumg,ci
from p4704_score import sq
def compare(tg):
    f=R/tg[0];a=np.load(f/'arms.npz')
    energy=np.load(f/'trace.npz')['energy'].astype(float)
    order=read(f/'audit.json')['arms']
    def state(k):
        se=energy[:,:,order.index(k),1].sum(0)
        return 1-sumg(se)/sumg(energy[:,:,0,2].sum(0))
    def end(k):
        return 1-sumg(sq(center(a[k])-center(a['target'])))/sumg(sq(center(a['F000'])-center(a['target'])))
    out=dict(bgState=ci(state('F001')-state('F100')),nameEnd=ci(end('F100')-end('F001')))
    scores=[]
    for k in ['F100','F001','Qall']:
        scores.extend([ci(state(k)),ci(end(k))])
    write(R/f'{tg}_compare.json',dict(out,scores=scores))
    print(tg,out,np.round(np.array(scores)[:,0],4))
    return scores
if __name__=='__main__':
    draw('compare','写回的向量更相似，颜色响应就更接近吗？',
         '探索性复算。蓝色以六处 V 的变化为目标，绿色以末位十一色的变化为目标。各自计算 R（%），比较同一目标下的排序。',
         ['只换物名打分 · V','只换物名打分 · 颜色','只换背景内容 · V','只换背景内容 · 颜色','换全部 Q · V','换全部 Q · 颜色'],
         pct([compare(t)for t in MODELS]),shades=[blue,green]*3)
