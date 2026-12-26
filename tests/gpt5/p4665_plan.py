from p4664_base import B as prev, P, ROOT, code, Q, G, read,write,check_write,sha,Tokenizer,Path,np,time
from collections import Counter
B=P/'p4665'
frames=[('Its usual color is',2,'none'),('Its color here is',1,'none'),('Its color is',1,'none'),
        ('Its color is',1,'pre'),('Its color is',1,'post'),('Its hue is',1,'none'),
        ('Its hue is',1,'pre'),('Its hue is',1,'post'),('Its normal color is',2,'none')]
protocol="""# P4665 · 2026-12-26 · 离线
原非量化权重逐层 FP32，Qwen3-14B / GLM4-9B-Chat-HF 串行，预算 12 GiB 磁盘、两模型各 3–15 分钟。核 P4664 摘要、快照、原输入。旧 usual 选样，旧 normal 仅交互系数未测。双模型双名称同色正确，四名称任两串在两个分词器中等长、目标与各供体无共享词片，两种供体按物体固定。匹配用次数最少及索引平局规则。
B8–12 只换完整物名 V，usual 比较真异名、同类同色他物和跨类同色他物的两种名称，另做同名自换。比较十一色目标减十竞争色分差漂移 RMS。先合并两名称后按目标类别重抽 5000 次。身份优势取同类他物另一语言减真异名，类别优势取跨类减同类，另报同语言对照和固定参照的响应。两模型区间均正才支持该面板的正优势，供体复用和人工分类限制推广。不同语言分开换，不能把身份优势当作持久绑定。
跨类同色同语言固定作问词对照。hs14 名、属性词、is 分别取天然或扰动，共八格，其余保持扰动。另单救 usual/here/normal 槽或短句 Its。比较单救绝对误差下降与相对总体恢复率。长句 usual/color 与 color/here 对调属性槽，比较同一槽与另一槽，词形词义仍混杂。短句 color/hue × 无位移、属性词起整体后移一格、仅 is 后移一格，所有层只改 RoPE 序号，不加文本。分别估属性词到前文、到末位的间距影响。跨度效应用同一文本内部差，实词额外作用在同位置编码下用长句减短句，词义不足以与新增键的竞争区分。另报天然行为和共同答对子集。天然原题和自换分数偏差 <.005。
主预测对象为三对位置的二阶十一色中心化有符号交互，三项合报。只用同语言跨类供体。以目标整类留出，去除训练中碰到测试目标的供体，外层预报 usual 及 normal，normal 不进训练。可复用外部参照，单列双端不重合。零、均值、词形核、嵌入、hs4、hs8、早期合并核固定岭系数 .1。自然前向目标与已知参照，禁用色标、类别、受扰状态、测试标签。先存交叉预测再评分。相对零的能量下降与去模板均值后的个体误差均报告，同题预测和跨问预测分开。两模型均超零与词形、受体类重抽区间均为正才支持提前预报。三位置以外未测组合不推断。"""
def plan():
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    assert sha(prev/'final.json')=='17037c4239f3b503905756b27d6796f600f747701cef1a20f1e3a9bf217ee395'
    for f,h in read(prev/'final.json')['files'].items():assert sha(ROOT/f)==h
    src=read(prev/'source.json')
    for k,h in src.items():
        if 'model-' in k:print(time.strftime('%T'),k,flush=True)
        assert sha(ROOT/k)==h,k
    write(B/'source.json',src)
    (B/'protocol.md').write_text(protocol,'utf8')
    words=read(prev/'words.json')
    n=len(words)
    seq=[read(prev/(m+'_new.json'))for m in ['qwen','glm']]
    ok=np.stack([np.load(prev/d/'y.npy')[:,0].argmax(-1)==[a['gold']for a in words]for d in ['qs','gs']]).all((0,1))
    ts=[[tuple(tuple(r['ids'][r['start']:r['end']])for r in [m[2*l*n+i]for m in seq])for l in [0,1]]for i in range(n)]
    def valid(i,j):
        return all(len(u)==len(v) and not set(u)&set(v)for l in [0,1]for k in [0,1]if i!=j or l!=k for u,v in zip(ts[i][l],ts[j][k]))
    pool=[i for i in range(n) if ok[i] and valid(i,i)]
    panel=[]
    uses=Counter()
    for i in pool:
        options=[[j for j in pool if i!=j and valid(i,j) and words[i]['gold']==words[j]['gold'] and (words[i]['group']==words[j]['group'])==same]for same in [True,False]]
        if all(options):
            a,b=[min(o,key=lambda j:(uses[j],(j-17*i)%n))for o in options]
            panel.append([i,a,b]);uses.update([a,b])
    print('panel',len(panel),len(uses),Counter(words[i]['group'] for i,a,b in panel),flush=True)
    write(B/'panel.json',dict(triples=panel,frames=frames,pool=pool))
    for tag,folder in [('qwen',Q),('glm',G)]:
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        rows=[];arms=[];lookup={}
        def row(i,l,f):
            if (i,l,f) in lookup:return lookup[i,l,f]
            suffix,off,gap=frames[f]
            name=words[i]['names'][l]
            text='Item:\n'+name+'\n'+suffix
            ids=tok.encode(text).ids
            start=len(tok.encode('Item:\n').ids);end=start+len(ts[i][l][0])
            a=end+1+off
            assert tok.decode(ids[start:end])==name
            assert tok.decode(ids[a:a+1]).strip() in ['color','hue'] and tok.decode(ids[-1:]).strip()=='is'
            assert ids[start:end]==list(ts[i][l][int(tag=='glm')])
            pos=[k+int((gap=='pre' and k>=a)or(gap=='post'and k==len(ids)-1)) for k in range(len(ids))]
            lookup[i,l,f]=len(rows)
            rows.append(dict(obj=i,lang=l,frame=f,text=text,ids=ids,start=start,end=end,attr=a,pos=pos,adj=end+1+(int(off==1)*2 if f==1 else int(off==2))))
            return len(rows)-1
        for i,a,b in panel:
            for l in [0,1]:
                for f in range(len(frames)):
                    for j,h,mode in ([(i,1-l,'alias'),(a,1-l,'peerX'),(b,1-l,'farX'),(a,l,'peer'),(i,l,'self')] if f==0 else [])+[(b,l,'far')]:
                        arms.append(dict(rec=row(i,l,f),donor=row(j,h,f),mode=mode))
        write(B/(tag+'.json'),dict(rows=rows,arms=arms))
        print(tag,len(rows),len(arms))
if __name__=='__main__':plan()
