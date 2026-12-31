from p4756_panel import *
def fmt(v):
    if v is None:return '无'
    if isinstance(v,float):return f'{v:.5f}'
    if isinstance(v,list):return f'{v[0]:.5f} [{v[1]:.5f}, {v[2]:.5f}]'
    return str(v)
def main():
    s={k:read(R/(k+'_summary.json'))for k in MODELS};z={k:read(R/(k+'_extra.json'))for k in MODELS}
    common=read(R/'common.json')
    docs={k:read(R/(k+'.json'))for k in MODELS}
    ov={k:read(R/(k+'_overlap.json'))for k in MODELS}
    period={k:read(R/(k+'_period.json'))for k in MODELS}
    result=dict(period=period,overlap=ov,phase=4756,local=True,models=list(s),scores=s,extra=z,common=common,conditions=A,train=16,held=32,
        decisions={k:m['gate']for k,m in s.items()},audit=read(R/'audit.json'),key='r=(m0+m1)/2, b=(m0-m1)/2, double iff r>|b|',
        limits=['short English prefixes','forced minimal glosses','first token used in discovery','only 3 greedy tokens','exploratory, same templates','no weight updates'])
    write(R/'conclusion.json',result)
    t=['# P4756　语境竞争与动态补偿','[实验记录](README.md) · [预注册](protocol.md) · [输入](rows.json) · [逐条输出](case_results.jsonl) · [汇总](conclusion.json) · [复核](audit.json)','![局部图谱](paths.png)']
    def section(h,p,n):
        t.extend(['','## '+h,'',p,'','| '+n+' |','|'+'---|'*(1+n.count('|'))])
    def row(*a):t.append('| '+' | '.join(map(fmt,a))+' |')
    section('留出行为','32 对场景，64 个多义词，2 个句式，2 种语境。每题各有两个同长度续写，双中指两语境都选对原目标释义。错词保留原候选。','模型 | 输入 | 单题 /256 | r 正 /128 | 双中 /128 | 两种措辞都双中 /64 | r | 平均绝对 b')
    for k,v in s.items():
        for key,m in zip(['原词','同主题错词','it'],v['controls']):
            row(k,key,m['single'],m['positive'],m['double'],m['bothFrames'],m['r'],m['absB'])
    t.append('\n三模型共同满足的组数为 r 正 '+str(len(common['positive']))+'/128，真词双中 '+str(len(common['naturalDouble']))+'/128，真词双中且两种对照都未双中 '+str(len(common['controlled']))+'/128。两词两角色各自击败另外三项的共同组数为 '+str(len(common['joint']))+'/64。')
    section('候选与自由续写','四选以同场景两个目标各两份释义比较。短续写从原提示开始连续取三个最高分词元，不给定答案，不对同义表述做盲评。','模型 | 四选 /256 | 两目标四题均胜 /64 | 排除两对照 /128 | 贪心前两片匹配 /256 | 含句号三片匹配 /256 | crane 鸟类 | crane 工地')
    for k,e in z.items():row(k,e['correct'],sum(map(sum,e['joint'])),s[k]['eligible'],e['twoWords'],s[k]['freeHit'],*[x['free']for x in e['example']])
    section('语境响应与释义偏好','除最后一行实际模型输出外，中间层使用末端归一化与词表头近似读出，包含给定候选前文。与终点的相关性为事后测量。共享份额为两目标末位角色位移半和的能量除以半和与半差总能量。','模型 | hs | r | 平均绝对 b | r 真减错 | r 与终点相关 | b 与终点相关 | 共享份额')
    for k,v in s.items():
        for j,m in v['lens'].items():
            row(k,j,m['r'][0],m['absB'][0],m['vsWrong'],m['rCorr'],m['bCorr'],z[k]['layers'][j]['last']['shared'])
    section('原生功能群','每层列发现排序前 8 位，原生索引从 0 开始。完整名单见模型目录 pred层号.npz 及汇总 activated。贡献归于整组。','模型 | 层 | 目标组 | 活跃对照')
    for k,v in s.items():
        for j,m in v['activated'].items():row(k,'B'+j,*[', '.join(map(str,m[key][:8]))for key in ['indices','ctrl']])
    section('跨层干预与救援','受损指两层同时去掉原有角色半差。恢复计数仅统计原本双中、受损后失去双中而该臂重新双中的组。误伤指原样和受损均双中、该臂失效。','模型 | 操作 | r | 平均绝对 b | 相对受损 Δr | KL | 双中 /128 | 相对原样失去 | 恢复 | 误伤')
    for k,v in s.items():
        for name,m in v['arms'].items():row(k,name,m['r'][0],m['absB'][0],m['gain'],m['kl'][0],m['double'],m['harm'],m['recovered'],m['hurt'])
    section('主比较与并行路径','下界大于零记作支持有向变化。损伤为原样减消融，救援为预测减对照。层间交互为双损失减两个单损失。解钳比较为两层受损减钳原样。按场景族重采样 2000 次，未校正多重比较。','比较 | Qwen | GLM | Llama')
    labels=['真减错','真减 it','联合损伤','损伤超过等幅组','损伤超过错词','损伤超过 it','层间交互','注意解钳','MLP 解钳','联合解钳','解钳交互','预测减受损','预测减错位','预测减随机','预测减 hs14','预测减反向','r 绝对误差下降','b 绝对误差下降']
    for name,lab in zip(s['qwen']['ci'],labels,strict=True):row(lab,*[v['ci'][name]for v in s.values()])
    section('写入方向与幅度','度量在 down 之后、后归一化之前。幅比按题平均，误差降幅以零修正为基线。最后两列将同场景两词的写入拆为半和与半差后分别计算。','模型 | 层 | 输入 | 方向余弦 | 幅比 | 幅度相关 | 误差降幅 | 共同余弦 | 个体余弦')
    for k,v in s.items():
        for j,m in v['activated'].items():
            for label in ['early','receiver','wrong','random']:
                a=m[label];d=z[k]['layers'][j]['forecast']
                row(k,j,label,a['cos'],a['ratio'][0],a['normCorr'],a['score'],*[d[name]['cos'][0] if label=='receiver'else None for name in ['shared','personal']])
    section('误差方向复查','在 (r,b) 二维平面上，相对原状态的偏移 e 加上解钳或回填带来的 v。误差降低需要 −2〈e,v〉>‖v‖²。事后分析。','模型 | 操作 | 方向相反 /128 | 实际改善 /128 | 平方误差下降')
    for k,e in z.items():
        for name,m in e['dynamic'].items():row(k,name,m['opp'],m['lower'],m['change'])
    section('去直接词形重合','事后敏感性分析。剔除场景两词元与两个候选任意内容词元完全重合的组，另以 P4752–55 的词义 name 字段检查历史复现。受测场景等权，不同子集不能当随机分组。','模型 | 子集 | 组数 | 场景对 | 双中 原词/错词/it | r 真减错 | r 真减 it')
    for k,m in ov.items():
        for label,g in m.items():row(k,label,g['n'],g['families'],' / '.join(map(str,g['double'])),g['realVsWrong'],g['realVsIt'])
    section('句号敏感性','事后去掉句号重算，改为每两个内容词元取均值。失去双中列为场景对起始行号，非样本数。','模型 | 赢家改变 /256 | 去句号双中 /128 | 含句号失去双中 | 去句号失去双中 | 去句号损伤 | 超过错词')
    for k,m in period.items():row(k,m['flipByPeriod'],m['wins'][0],str(m['registeredLost']),str(m['firstLost']),m['damage'],m['moreWrong'])
    section('逐片贡献','三项之和是整段 r 的联合损伤或预测相对受损的增量。事后拆分，发现时按首片筛选。','模型 | 端点 | 首词元 | 第二词元 | 句号')
    for k,e in z.items():
        for label,m in e['parts'].items():row(k,label,*m)
    (R/'atlas.md').write_text('\n'.join(t)+'\n','utf8')
    print(result['decisions'])
if __name__=='__main__':main()
