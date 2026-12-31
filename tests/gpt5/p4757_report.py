from p4757_score import *
def fmt(t):return '%.5f [%.5f, %.5f]'%tuple(t) if t else '无'
def table(t,rows):
    lines.append('| '+' | '.join(t.split())+' |')
    lines.append('|'+'---|'*len(t.split()))
    lines.extend('| '+' | '.join(str(x)for x in row)+' |'for row in rows)
    lines.append('')
if __name__=='__main__':
    lines=['# P4757　共享首片之后的词义选择','', '每个模型留出 32 词 × 两种句式，每组有相反的两个场景。下表按词或成对换词单元重采 2,000 次，括号为探索性 95% 区间。分数为自然对数。','']
    scores={k:read(R/(k+'_summary.json'))for k in MODELS}
    traces={k:read(R/(k+'_trace.json'))for k in MODELS}
    rows=read(R/'rows.json')
    opts=[];clean=[];strict=[]
    for k in MODELS:
        v=np.load(R/(k+'_matrix.npz'))['original']
        ok=v[:,0]>abs(v[:,1]);clean.append(ok[0]);strict.append(ok[0]&~ok[1]&~ok[2])
    both=np.all(clean,axis=0);only=np.all(strict,axis=0)
    out=dict(run='P4757',status='offline exploratory',scores=scores,open={k:read(R/(k+'_open.json'))for k in MODELS},shared=int(both.sum()),specific=int(only.sum()),specificRows=(TRAIN+2*np.where(only)[0]).tolist(),
        caveats=['teacher-forced candidate nouns','two fixed prompt frames','training dose targets use in-sample write estimates','no client or center','not population-wide or general semantic necessity'])
    write(R/'conclusion.json',out)
    lines.append('三模型共同双中 %d/64，且三模型各自换错词和 it 都不双中的仅 %d/64。后者仅作更严格的筛选，不识别唯一语义机制。'%(out['shared'],out['specific']))
    lines.append('')
    table('模型 原词双中 错词双中 it双中 损伤词数 选量后双中 新伤 全门',[[k,*[q['double']for q in y['controls']],y['selected']['lostWords'],y['selected']['selectedDouble'],y['selected']['hurt'],y['gate']['accepted']]for k,y in scores.items()])
    for k,y in scores.items():
        t=traces[k];end=y['end'];u=y['ci']
        q=out['open'][k]
        lines.extend(['## '+k,'','场景响应 r 在两个场景切换读法时增大。b 为两场景固定候选顺序的平均偏好。下表真减错为 r 双差。状态双差在 particular 位置计算，两个句式同词方向余弦减循环错开两词后的方向余弦。hs0 的该位置完全相同，零向量无方向。非末层均为近似读出。',''])
        lines.extend(['事后核对，分母 128。自然首片命中 particular 共 %d 次。给定 particular 后，目标词在 78 词内第一 %d 次，全词表第一 %d 次，消融造成全词表首选变化 %d 次。'%(q['freeCommon'],q['restricted']['clean']['first'],q['full']['clean']['first'],q['full']['both']['change']),''])
        table('hs 原词r 平均绝对偏好 真减错 词场双差RMS 跨句式余弦优势',[[j,round(row['r'][0],4),round(row['absB'][0],4),fmt(row['vsWrong']),round(t['states'][j]['state']['rms'],5),fmt(t['states'][j]['state']['wordInteraction']['gap'])if int(j)else '无']for j,row in y['lens'].items()])
        table('层 旧群双差余弦优势 新群双差余弦优势 预测写入方向余弦hs14 加入接收入口后',[[j,fmt(h['chosen']['wordInteraction']['gap']),fmt(h['new']['wordInteraction']['gap']),fmt(y['activated'][j]['early']['cos']),fmt(y['activated'][j]['receiver']['cos'])]for j,h in t['units'].items()])
        lines.extend(['下表 drop 为原样 r 减该条件的 r。KL 为内容词位置的全词表偏离。新伤指原样双中、联合消融仍双中、该条件却失守。',''])
        table('操作 r损失 最弱分差均值 双中 失守 恢复 新伤 KL',[[name,fmt(row['drop']),round(row['margin'][0],5),row['double'],row['harm'],row['recovered'],row['hurt'],round(row['kl'][0],6)]for name,row in y['arms'].items()])
        table('对照 平均差和区间',[[v,fmt(u[p])]for p,v in [('vsControl','旧群损伤减等幅'),('moreWrong','旧群损伤减错词'),('moreIt','旧群损伤减it'),('interaction','联合损伤减两个单层之和'),('weak','最弱分差损伤'),('weakEligible','自然双中子集最弱分差损伤'),('gain','选量后最弱分差增量'),('shuffle','选量相比错位'),('random','选量相比随机'),('selectedR','选量后r增量'),('absoluteBias','选量后绝对偏好增量')]])
        table('预测目标 r平均绝对误差 r胜发现均值 b平均绝对误差 b胜发现均值',[[name,*[fmt(v[g][t])for g in ('r','b')for t in ('mae','advantage')]]for name,v in y['forecast'].items()])
        lines.extend(['选量和保护 '+str(y['selected']),'','判据 '+str(y['gate']),'','给定内容后单独计句号，句号的 r 损失为 '+fmt(end['dot']['effect'])+'。加入句号使原样双中资格变化 %d/64。'%end['contentVsPunctuation'],''])
        table('句号相对比较项 语境响应损失 逐候选平均绝对变化',[[name,fmt(a['effect']),fmt(a['abs'])]for name,a in zip(['逗号']+['EOS '+str(p)for p in end['cols'][2:]],[end['comma'],*end['eos']])])
        table('剂量 发现集实际增益 留出预测增益 留出实际增益',[[A[j],round(f,5),round(g,5),round(h,5)]for j,f,g,h in zip(q['doseOrder'],q['trainingGain'],q['predGain'],q['realGain'])])
        lines.append('留出双场景原文和三步贪心片段。末列记录加入句号是否改变原样双中判定。')
        lines.append('')
        free=read(R/k/'free.json');tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
        table('行号 目标 句式 贪心片段0／1 最弱分差 消融后 选量 标点改判',[[c['id'],c['word'],c['frame'],' ／ '.join(tok.decode(a).replace('|','/').replace(chr(10),'↵')for a in free[n*2:n*2+2]),round(c['before'],4),round(c['after'],4),c['dynamic'],c['periodChange']]for n,c in enumerate(t['cases'])])
    (R/'atlas.md').write_text('\n'.join(lines).replace('留出双场景原文','留出双场景索引'),'utf8')
    print(out['shared'],out['specific'])
