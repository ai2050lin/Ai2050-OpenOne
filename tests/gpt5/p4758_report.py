from p4758_score import *
def interval(a):
    return '%.5f [%.5f, %.5f]'%tuple(a)
def table(labels,items):
    lines.extend(['','| '+' | '.join(labels.split())+' |','|'+'---|'*len(labels.split())])
    for vs in items:lines.append('| '+' | '.join(map(str,vs))+' |')
    lines.append('')
lines=['# P4758　词与场景共同变化时，谁赢得自然下一词？','',
'主表按 48 个词族第二句式的 192 个四格单元计。前 32 族迁移自 P4756，最后 16 族为补充题材。95% 区间按词族重采样，仅供探索。','']
data={}
for k in MODELS:
    v=read(R/f'{k}_summary.json')
    p=read(R/f'{k}_parts.json')
    a=read(R/f'{k}_review.json')
    s=v['primary'];m=s['arms'];c=s['ci']
    lines.extend(['## '+k,'','各操作的损失为原样减操作后。分差 m 对照全词表最强替代，跨义差只对照同词另一场景的标志。'])
    table('切分 题数 原胜 消融胜 选量胜 失守 恢复 新伤 m损失 选量增益',[[n,y['n'],y['arms']['clean']['win'],y['arms']['both']['win'],y['selected'],y['arms']['both']['lost'],y['restored'],y['newHarm'],interval(y['ci']['loss']),interval(y['ci']['gain'])] for n,y in list(v.items())[:4]])
    table('操作 m损失 跨义差 同场景词差 第一名命中 换首选 KL',[[n,interval(t['loss']),round(t['sense'][0],4),round(t['word'][0],4),t['win'],t['changed'],round(t['kl'][0],6)]for n,t in m.items()])
    table('比较 分差及区间',[[key,interval(row)]for key,row in c.items()])
    lines.append('按零、半、全、双、反的选量题数为 '+str(s['picks'])+'。同剂量的错族和随机比较分别见 shift 和 random。')
    table('起点 题数 失守 选量后新增失守 m损失 选量增益',[[n,*[v1[q]for q in ('n','lost','other','loss','gain')]]for n,v1 in s['split'].items()])
    lines.append('场景、目标词和末位的四格交互均以同族跨框架余弦减错位一族的余弦记账。零向量无方向。hs 层候选读出仅最后一层为原模型终值。')
    table('hs 场景首 场景次 物名 末位 跨义差 同景词差',[[n,*['无'if t is None else round(t['gap'][0],4)for t in row['state']],interval(row['sense']),interval(row['word'])]for n,row in v['trace'].items()])
    lines.append('修正方向在 down 输出空间测量。误差改善以零预测为基准，负值即更差。事后四格投影同时使用四个预测，未用于原模型救援。')
    table('层 可用状态 方向余弦 长度比 误差改善 交互占比 仅留交互误差改善',[[j,n,interval(t['direction']),round(t['strength'][0],4),round(t['sseGain'],5),round(p[j][n]['percent'][3],4)if 'percent'in p[j][n]else '无',round(p[j][n]['projected'],5)]for j,unit in v['units'].items()for n,t in list(unit['projection'].items())[:4]])
    strict=sum(all(z['status'][0]=='S'for z in a['records'][n:n+4])for n in range(0,192,4))
    exact=int((np.load(R/k/'output.npz')['margin'][0,test].reshape(-1,4)>0).all(1).sum())
    lines.append('原样四格都命中预设标志的家族 %d/48，四段都被判为支持目标义或兼容类属的家族 %d/48。'%(exact,strict))
    lines.append('三片短续写的事后人工阅读。S 支持目标义或兼容类属，W 明确另一场景义，O 偏题，U 不足判断，G 引导或格式。非盲，不能用作独立验收。')
    table('条件 S W O U G 首片引导 标志外S',[[n,*[x['totals'].get(c1,0)for c1 in 'SWOUG'],x['guide'],x['outsideSupport']]for n,x in zip(['自然','消融','选量'],a['counts'])])
    table('行 目标 场景 原样 消融 选量 三次判读',[[t['id'],rows()[t['id']]['word'],rows()[t['id']]['scene'],*[q.replace('|','/').replace(chr(10),'↵')for q in t['words']],t['status']]for t in a['changes']])
    data[k]=dict(**v,allFourMarkers=exact,allFourSupport=strict,parts=p,review=a['counts'],wrong=a['wrongAfter'],passes=s['continuousDamage']and s['continuousRepair']and len(set(x//8 for x in a['wrongAfter']))>=3 and sum(t['status']=='SWS' for t in a['records'])*2>=len(a['wrongAfter']) and not any(t['status']=='SSW' for t in a['records']) and not s['newHarm'])
(R/'atlas.md').write_text('\n'.join(lines),'utf8')
# Preserve all component outcomes regardless of pass/fail.
write(R/'conclusion.json',dict(phase=4758,offline=True,scores=data,limitations='Markers are not exhaustive. Three tokens, exploratory unblinded judgments. Evaluate gates per model.'))
