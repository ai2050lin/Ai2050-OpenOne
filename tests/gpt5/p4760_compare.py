"""Exploratory cross-model comparisons on matched word identities. No pooling of repeated answers as independent trials."""
from p4760_score import *
def rank(x):
    a=np.asarray(x)
    return np.sum(a[:,None]>a[None,:],1)+.5*np.sum(a[:,None]==a[None,:],1)
def corr(x,y):
    return np.corrcoef(rank(x),rank(y))[0,1]
def main():
    records={k:read(R/f'{k}_extra.json')['family']for k in MODELS};keys=list(records)
    assert all([r['word']for r in data]==[r['word']for r in records[keys[0]]] for data in records.values())
    def pull(n):return np.array([[r[n]for r in data]for data in records.values()])
    common=pull('both').all(0)
    a=pull('C');b=pull('loss');c=pull('adv')
    checks={}
    for key,mask in [('all',np.ones(a.shape[1],bool)),('three_positive',common)]:
        def words(x):return [r['word']for r,t in zip(records[keys[0]],x&mask)if t]
        checks[key]=dict(n=int(mask.sum()),negative=words((a<0).all(0)),positive=words((a>0).all(0)),damage=words((b>0).all(0)),adv=words((c>0).all(0)))
    doc=['# 跨模型逐词比较（事后诊断）','','每个词只计一次。C 为禁读损失减开放损失。C 为负表示后续重读放大了初始替换造成的损失。方向相同不等于单词级显著或真实串义。','']
    for label,st in checks.items():
        doc+=[f"**{label}** 共 {st['n']} 词，三模型 C 同负 {len(st['negative'])}，同正 {len(st['positive'])}。三模型开放损失同正 {len(st['damage'])}，跨表达修复均胜 work 的有 {len(st['adv'])}。",'']
    doc+=['按 B 两义均值计算。三个模型各自的 C、开放损失和跨表达修复优势均以 nat 计。四正交集要求三个模型原样 A/B 两义候选均领先，不保证自由生成正确。','','词 | 四正交集 | C-Q | C-G | C-L | 开放损失Q | 开放损失G | 开放损失L | 修复优势Q | 修复优势G | 修复优势L','|'.join(['---']*11)]
    for i,r in enumerate(records[keys[0]]):
        doc.append(' | '.join([r['word'],str(common[i]),*[f'{v:.3f}'for v in np.r_[a[:,i],b[:,i],c[:,i]]]]))
    vals={}
    shared={k:measures(phrases(k)[2]['full'],test,common)for k in MODELS}
    doc+=['','### 三模型共同四正子集','','模型 | 词数 | D开 | D禁 | C | 回填 | 跨表达增量 | 胜 work','---|---|---|---|---|---|---']
    for k,z in shared.items():
        cells=[f"{u[0]:+.3f} [{u[1]:+.3f}, {u[2]:+.3f}]" for u in [z['ci'][n]for n in ('open','blocked','comp','repairKV','repairAcross','repairSpecific')]]
        doc.append(' | '.join([k,str(z['n']//2),*cells]))
    for name,x in [('C',a),('loss',b),('adv',c),('specificCos',pull('specificCos'))]:
        vals[name]=[float(corr(x[i],x[j]))for i,j in [(0,1),(0,2),(1,2)]]
    doc+=['','逐词 Spearman 相关只作描述。列顺序 Qwen–GLM、Qwen–Llama、GLM–Llama。','']
    for key,v in vals.items():doc.append('- '+key+' '+', '.join(f'{a:.3f}'for a in v))
    write(R/'cross.json',dict(checks=checks,spearman=vals,shared=shared))
    (R/'cross.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
if __name__=='__main__':main()
