from p4709_panel import *
def interval(c):
    return f'{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]'
def table(head,lines):
    print('| '+' | '.join(head.split())+' |')
    print('| '+' | '.join(['---']*len(head.split()))+' |')
    for row in lines:print('| '+' | '.join(map(str,row))+' |')
    print()
if __name__=='__main__':
    tags=list(MODELS)
    docs=[read(R/f'{tag}_metrics.json')for tag in tags]
    extra=[read(R/f'{tag}_extra.json')for tag in tags]
    print('### 双向因果测量\n')
    table('模型 异偏好组数 自然命中 完整改指命中 完整换答 同偏好组换答 双向均命中时改指命中',[
        [t,e['eligibleGroups'],*[str(e['distinct'][k])+'/'+str(e['distinct']['rows']) for k in ['calHit','oppositeHit','flip']],str(e['equal']['flip'])+'/'+str(e['equal']['rows']),str(a['redirect'])+'/'+str(a['rows'])]
        for t,q,o in zip(tags,docs,extra)for e,a in [(q['effects'],o['strata']['distinctBoth'])]])
    table('平均分差变化 Qwen GLM Llama',[[name,*[interval(q['effects'][k]['all'])for q in docs]]for k,name in [('initial','自然'),('h','只换六处'),('v','只换提示V'),('full','联合'),('overH','六处超等幅乱序'),('overV','V超等幅乱序'),('interaction','联合减两单换'),('absInteraction','交互绝对值'),('extraRms','交互55分差RMS')]])
    table('模型 指标 双原 双近 三原 三近 三减双 近减原 差中差',[[t,name,*[f'{c[0]:+.3f}'for c in v['cell']],*[interval(v[p])for p in ['count','lex','both']]]for t,q in zip(tags,docs)for k,name in [('initial','自然'),('full','联合'),('advantage','V减六处'),('interaction','交互')] for v in [q['effects'][k]]])
    print('### 无干预时的预报\n')
    table('模型 切分 R% 分差RMSE 赢家 前二集合 领先MAE 真前二有向MAE 低领先赢家',[
        [t,k,round(v['R']*100,2),round(v['gapRMSE'],3),str(v['hit'])+'/'+str(v['n']),str(v['pair'])+'/'+str(v['n']),round(v['leadMAE'],3),round(v['actualPairMAE'],3),str(v['lowHit'])+'/'+str(v['low'])]
        for t,q in zip(tags,docs)for k,m in q['initial'].items()for v in [m['full14']]])
    table('初始R增量 Qwen GLM Llama',[[k,*[interval(q['initial']['primary']['gain'][k])for q in docs]]for k in ['mean','full0','full8','plain14','last14']])
    print('### 先校准九格再预测其余剂量\n')
    keys=['constant','plane','addQuad','bilinear','quadratic','tensor','saturated','local']
    table('模型 范围 '+' '.join(keys),[[t,k,*[round(m[j]['R']*100,2)for j in keys]]for t,q in zip(tags,docs)for k,m in q['dose'].items()])
    table('模型 范围 胜plane 胜addQuad 分差RMSE 赢家 低领先赢家',[[t,k,interval(m['gain']['plane']),interval(m['gain']['addQuad']),round(v['gapRMSE'],3),str(v['hit'])+'/'+str(v['n']),str(v['lowHit'])+'/'+str(v['low'])]for t,q in zip(tags,docs)for k,m in q['dose'].items()for v in [m['local']]])
    table('模型 范围 事件 出现组数 检出/实际 误报 漏报 颜色也对 F1% 达标',[[t,k,e,v['groups'],str(v['tp'])+'/'+str(v['n']),v['fp'],v['fn'],v['exact'],round(100*v['F1'],1)if v['F1']!=None else '无', '是'if v['usable']else '否']for t,q in zip(tags,docs)for k,m in q['dose'].items()for e in ['flip','lowFlip','third']for v in [m['local'][e]]])
    print('### 补充诊断，事后分析\n')
    table('模型 共同水平R 指向半差R',[[t,*[interval(c)for c in q['initialPair']['full14']]]for t,q in zip(tags,extra)])
    table('模型 范围 共享增益 四条件增益 逐题单轴 单轴上限 逐题多方向',[[t,k,*[round(m[v]['R']*100,2)for v in ['two','fourType','ownAxis']],round(m['lineCeiling']*100,2),round(m['local']['R']*100,2)]for t,q in zip(tags,extra)for k,m in q['diagnostics'].items()])
    tr=[read(R/f'{t}_transfer.json')for t in tags]
    table('模型 范围 饱和减局部ΔR 饱和赢家 饱和翻转F1% 饱和第三色F1% 跨族共享R% 分条件共享R% 自然反题代全换R% 全预测赢家%',[
        [t,k,interval([-d['gain']['saturated'][i]for i in (0,2,1)]),str(s['hit'])+'/'+str(s['n']),
        round(s['flip']['F1']*100,1),round(s['third']['F1']*100,1),
        *[round(d[v]['R']*100,2)for v in ['shared','four','natural']],round(d['blind']['acc']*100,2)]
        for t,z in zip(tags,tr)for k in ('interp','extra')for d in [z[k]]for s in [d['saturated']]])
    table('模型 原始分层 行数 内插改答色也正确 反向改答色也正确',[
        [t,k,x['rows'],*[str(x[v]['flipHits'])+'/'+str(x[v]['flips'])for v in ('interp','extra')]]
        for t,z in zip(tags,extra)for k,x in z['strata'].items()if k in ('correct','wrong','distinctBoth','low','high')])
    table('模型 联合效应三减双背景一 背景二 提示V权重至少八成 六处权重至少八成',[
        [t,*[interval(c)for c in q['effects']['full']['fill']],*z['weights']['all'][:2]]
        for t,q,z in zip(tags,docs,tr)])
