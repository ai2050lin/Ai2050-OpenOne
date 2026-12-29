"""Exploratory concordance of 496 unordered between-class edges. No iid edge tests."""
from p4752_panel import *
def relations():
    cats=[r['cl'] for r in read(R/'rows.json')[:4096:128]]
    I,J=np.triu_indices(len(cats),1)
    def off(x):return (x[I,J]+x[J,I])/2
    def residual(x):
        # Strip each category's overall tendency to be near other classes.
        y=x.copy();np.fill_diagonal(y,0)
        n=len(y);t=y.sum(1);a=(t-t.sum()/(2*(n-1)))/(n-2)
        return off(y-a[:,None]-a[None,:])
    def corr(x,y):
        if min(np.std(x),np.std(y))<1e-8:return None
        return float(np.corrcoef(x,y)[0,1])
    out={};stages={}
    md=['# P4752 · 跨层类别关系','',
     '各类别的留出词对应发现类别中心的平均余弦，两个方向取均值。去对角线，再扣除每类对其余类别的平均亲近倾向（最小二乘加性项）。比较 496 条无序边的 Pearson 相关。没有给这些共享端点的边赋予独立样本量。每一步均为探索，类表不是自然界唯一的分类。','']
    for k in MODELS:
        D=read(R/k/'audit.json')['points'][-1]
        m=np.load(R/k/'geometry.npz');X={key:(m[key].astype(float)+m[key].astype(float).T)/2 for key in m.files}
        E={key:residual(v) for key,v in X.items()}
        stages[k]=[E[x] for x in ['name0','name8','question14','last14','mlp'+str(D-4),'last'+str(D)]]
        md+=['## '+k,'','|观测|相对字形|相对物名嵌入|相对物名 hs8|相对末位最终状态|','|---|---:|---:|---:|---:|']
        out[k]={}
        for key,e in E.items():
            a=[corr(e,E[h])for h in ['letters','name0','name8','last'+str(D)]]
            out[k][key]=a
            md.append('|'+key+'|'+'|'.join('—' if z is None else f'{z:.3f}'for z in a)+'|')
        md+=['','物名 hs[8] 亲近程度最高的十条调整后关系','']
        for u in E['name8'].argsort()[::-1][:10]:
            md.append(f"- {cats[I[u]]} × {cats[J[u]]}　{E['name8'][u]:.3f}")
        md+=['']
    md+=['## 同名量的模型间关系','','|比较|嵌入|物名 hs8|属性 hs14|末位 hs14|倒四层乘积|末位最终状态|','|---|---:|---:|---:|---:|---:|---:|']
    for a,b in [('qwen','glm'),('qwen','llama'),('glm','llama')]:
        cs=[corr(x,y)for x,y in zip(stages[a],stages[b])]
        md+=['|'+a+' × '+b+'|'+'|'.join(f'{x:.3f}'for x in cs)+'|']
    (R/'relations.md').write_text('\n'.join(md)+'\n','utf8')
if __name__=='__main__':relations()
