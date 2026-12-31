"""All family-by-family relations at all checkpoints. Post hoc inspection with no additional fits."""
from p4759_score import *
def matrix(k):
    d=R/k;pos=['scene1','scene2','word','end']
    data={};rows=[]
    for n in read(d/'audit.json')['points']:
        z=np.load(d/f'h{n}.npy',mmap_mode='r')
        for name,hs in zip(pos,z):
            y=interaction(hs[T:].astype(float)).reshape(32,2,4,-1)[:,:,0]
            a,b=y[:,0],y[:,1]
            if max(norm(a).max(),norm(b).max())<1e-6:continue
            assert min(norm(a).min(),norm(b).min())>0
            v=(a/norm(a)[:,None])@(b/norm(b)[:,None]).T
            data[f'{name}_{n}']=v
            diag=np.diag(v);neg=v.copy();np.fill_diagonal(neg,np.nan)
            rows.append(dict(layer=n,pos=name,matched=ci(diag),other=float(np.nanmean(neg)),
               nearest=int((diag>np.nanmax(neg,axis=1)).sum()),reverse=int((diag>np.nanmax(neg,axis=0)).sum()),
               unsigned=int((abs(diag)>np.nanmax(abs(neg),axis=1)).sum())))
    np.savez(d.parent/f'{k}_relations.npz',**data)
    return rows
if __name__=='__main__':
    out=['# 交互方向图谱 · 事后检查','','将每族的第一词、第一场景定为正，另两格反号，双换同号。匹配方向以 A 为行、B 为列，矩阵存放在各模型的 *_relations.npz。零方向无余弦，不入表。每格先在原生全维计算，未降维。以同组 A、B 在 32 组中的最近邻检查跨句式可辨识性。两种句式共享词面，命中不能证明抽象语义身份。','',
    '模型 | hs | 位置 | 对角线均值 | 异组均值 | A找B | B找A | 不计正负A找B','---|---|---|---|---|---|---|---']
    allrows={}
    for k in MODELS:
        rows=matrix(k);allrows[k]=rows
        for a in rows:
            out.append(f"{k} | {a['layer']} | {a['pos']} | {a['matched'][0]:.4f} | {a['other']:.4f} | {a['nearest']} | {a['reverse']} | {a['unsigned']}")
    write(R/'relations.json',allrows)
    out+=['','### 行列次序（从 0 起）','','序号 | 词一 | 词二 | 场景一 | 场景二 | 两场景均未见','---|---|---|---|---|---']
    p=prompts()[T:];seen={r["scene"]for r in prompts()[:T]}
    for j in range(32):
        a,b,c=p[8*j:8*j+3]
        out.append(f"{j} | {a['word']} | {c['word']} | {a['scene']} | {b['scene']} | {not {a['scene'],b['scene']}.intersection(seen)}")
    (R/'relations.md').write_text('\n'.join(out)+'\n',encoding='utf8')
