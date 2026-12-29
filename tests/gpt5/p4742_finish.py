"""Tabulation, case export, local receipt and readback."""
from p4742_score import *
def finish():
    check_write(R,1<<28)
    stats={tag:read(R/f'{tag}_metrics.json')for tag in MODELS}
    v={tag:read(R/f'{tag}_verify.json')for tag in MODELS};tr=read(R/'transfer.json')
    lines=[]
    def table(name,h,fn,source=stats):
        lines.extend(['','### '+name,'','|模型|'+h+'|','|'+('---|'*(2+h.count('|')))])
        for k,m in source.items():
            for row in fn(m):
                lines.append('|'+k+'|'+'|'.join(('%.6g'%a if isinstance(a,float)else str(a)) for a in row)+'|')
    table('主检验，正值为改善，双侧 99.5833% 区间','指标|均值|下界|上界|过门|改善对数/392',lambda m:[[k,*a.values()]for k,a in m['main'].items()])
    table('提前预测 D，每模型 3136 行，近边界为事后按实际领先≤0.5分层','层|55排序|赢家|前二有序全对|预测领先中位|实际中位|原 MAE|四倍 MAE|实际前二方向正确率|物体差异减误|近边界命中|近边界数',lambda m:[[k,*[a[j]for j in ['rank','win','top2','med']],m['Dmedian'],a['mae'],a['mae4'],a['true_pair_rate'],*[m['within'][k][j]for j in ['skill','near','nearN']]]for k,a in m['early'].items()])
    table('技术与行为资格，按面板标签','十一色命中|全表首词命中|8行候选均对的物对|D与自然赢家相同|最大自检误差',lambda m:[[m['gold'],m['free'],m['eligible'],m['Dnat']['win'],max(m['audit'].values())]])
    table('自然路径因果结果，误差为55分差MSE，减误相对不补，负值为恶化','分组|对数|删早|删新增|两者删|同物另名|反向|同物另问|另问反向|另名去标签色|补前赢家一致|补后赢家一致',lambda m:[[k,*[a[j] for j in ['pairs','early','late','mid','alias','aliasWrong','frame','frameWrong','aliasNoGold','dropWin','aliasWin']]] for k,a in m['cross'].items()])
    table('跨名称事后分解，95%区间未校多重，零样本空缺','分组|对数|顺向投影|响应能量|减误|去标签色|补前|补后|救回|损伤|改善对数|MSE净减|下界|上界',lambda m:[[k,*a.values()]for k,a in m.items()if a['pairs']],tr)
    table('末位同色两物差向量的跨名、跨问余弦。零向量不解释','层|中位长度|日常跨名|植物跨名|跨问|无重片跨名|非零行数',lambda m:[[k,*a.values()]for k,a in m['continuity'].items()])
    table('末位同色差向量范数及角度','hs14|新增|两者余弦',lambda m:[[m['normEarly'],m['normLate'],m['earlyLateCos']]],v)
    table('等长敏感性，按两物长度差在两个名称下是否同号分组','组别|对数|新增方向余弦|正向减误|反向减误',lambda m:[[k,*a.values()]for k,a in m['length'].items()],v)
    table('自然目标单元激活差的有符号投影，注意力和MLP均按沿真实路径的加数，非组件消融','分支|hs14|注意力|此前MLP|RMS',lambda m:[[k,*a.values()]for k,a in m['attribution'].items()],v)
    table('自然目标单元与后五层。前两列投影至完整输出差或斜率差，最后两列仅投影至双钳净变化','测试|Gate|Up|双钳保留|交互|净变化RMS|只钳G|只钳U|净变化中G|净变化中U|原始RMS',lambda m:[[k,*m[k].values()]for k in ['targetSplit','suffixSplit']])
    table('自然路径末位逐层近似读出，比较最终十一色分数','hs|55排序|赢家相符|前二有序相符|领先中位|幅度MAE|色差RMSE',lambda m:[[k,*[a[j]for j in ['rank','win','top2','med','mae','rmse']]]for k,a in m['lens'].items()])
    table('逐块写入对目标归一化前分子差的投影，最后一块 MLP 在目标之后','分支|块|注意力|MLP',lambda m:[[k,*x]for k,a in m['path'].items()for x in a['perB']])
    (R/'tables.md').write_text('\n'.join(lines)+'\n','utf8')
    with (R/'case_results.jsonl').open('w',encoding='utf8')as file:
        for tag in stats:
            d=R/tag;doc=read(R/(tag+'.json'))
            a=np.load(d/'scores.npz');label=read(d/'arms.json');L=a['logits'];tokens=a['tokens']
            y=L[label.index('D')];p=np.load(d/'early.npz')['p14'];acc=rank(p,y)
            for i,row in enumerate(doc['rows']):
                case=dict(model=tag,index=i,input=row['text'],gold=vocab[row['gold']],pair=row['pair'],actual=tokens[0,i].tolist(),
                          natural=L[0,i].tolist(),predictedD=p[i].tolist(),D=y[i].tolist(),rank=acc[i],
                          hit=bool(L[0,i].argmax()==row['gold']),winners={k:vocab[int(L[j,i].argmax())]for j,k in enumerate(label)})
                file.write(json.dumps(case,ensure_ascii=False,allow_nan=False)+'\n')
    if 'tables'in sys.argv:return
    cases=(R/'case_results.jsonl').read_text('utf8').splitlines()
    assert len(cases)==9408
    for i,line in enumerate(cases):
        a=json.loads(line);assert a['model']==list(MODELS)[i//3136]and a['index']==i%3136 and len(a['actual'])==2
    for tag in stats:assert max(v[tag]['checks'].values())<.01
    for k,h in read(R/'seal.json').items():assert sha(ROOT/k)==h
    run='p4742-'+sha(R/'seal.json')[:16]
    write(R/'conclusion.json',dict(run=run,created=time.strftime('%F %T'),status='local_only',numpy=np.__version__,git='4cf790797bfc30ef4e8554fbc570b4892d730df6 plus local hashes',models=stats,summary=(R/'README.md').read_text('utf8').split('### 结果及意义')[-1]))
    files=[x for x in R.rglob('*') if x.is_file()and x.name!='final.json']+list(src.glob('p4742*.py'))
    write(R/'final.json',dict(run=run,sha256={str(p.relative_to(ROOT)):sha(p)for p in files},retain='Inputs and snapshot manifest, sealed forecasts and features, trajectory projections, causal interventions, first-token scores and failure cases, scripts and summaries for offline replication.'))
    for k,h in read(R/'final.json')['sha256'].items():assert sha(ROOT/k)==h
    print(run,len(cases),len(files))
if __name__=='__main__':finish()
