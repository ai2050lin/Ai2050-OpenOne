from p4710_panel import *
from p4709_tables import table,interval
def pct(x):return '—' if x is None else round(100*x,2)
def num(x):return round(x[0],3)
def lines():
    tags=list(MODELS)
    metrics={t:read(R/f'{t}_metrics.json')for t in tags}
    diag={t:read(R/f'{t}_diag.json')for t in tags}
    cau={t:read(R/f'{t}_causal.json')for t in tags}
    print('### 自然起点和指向半差\n')
    table('模型 预测器 C降误差% D降误差% 联合降误差% 赢家 前二集合 低领先赢家 分差RMSE',[
        [t,m,*[pct(z[k][0])for k in ['C','D','joint']],str(z['correct'])+'/'+str(z['n']),str(z['pair'])+'/'+str(z['n']),str(z['lowHit'])+'/'+str(z['low']),round(z['rmse'],3)]
        for t,d in metrics.items()for m in ['pair0','pair8','pair14','plain14','lex14','tail14']for z in [d['init']['main'][m]]])
    table('模型 C区间 D区间 较直接预测 较词嵌入 较词形核',[
        [t,interval(z['pair14']['C']),interval(z['pair14']['D']),*[interval(z['gain'][m]['joint'])for m in ['plain14','pair0','lex14']]]
        for t,d in metrics.items()for z in [d['init']['main']]])
    table('模型 三物条件 C降误差% D降误差% 联合降误差% 赢家 前二',[
        [t,k,*[pct(z[m][0])for m in ['C','D','joint']],str(z['correct'])+'/144',str(z['pair'])+'/144']
        for t,d in metrics.items()for k,v in d['init'].items()if k!='main'for z in [v['pair14']]])
    print('事后诊断中，固定相同句式、词族、形容词及次序，只换物体，将相隔18组的同构题相减。以18对为单位重抽。方向同号指真实和预测D的十一色内积为正，未要求幅度正确。\n')
    table('模型 原词D 近义D 换物C 换物D 同号% C误差份额%',[
        [t,interval(z['exact']['D']),interval(z['near']['D']),interval(z['all']['matchedC']),interval(z['all']['matchedD']),pct(z['all']['sign'][0]),pct(z['all']['Cpart'])]
        for t,d in diag.items()for z in [d['pair14']]])
    print('### 路径与上下文\n')
    table('模型 异色组 稳定组 稳定组内双向吻合行 双背景均值 O优势 O减双背景 O减I',[
        [t,z['n'],v['stableN'],str(v['stableBoth'])+'/'+str(v['stableN']*16),interval(z['bg'][0]),interval(z['cells'][2][0]),interval(z['OvsBG'][0]),interval(z['OvsI'][0])]
        for t,v in cau.items()for z in [v['adv']]])
    table('模型 条件 H效应 V效应 交互 H超乱序 V超乱序 原词V减H 近义V减H 稳定原词V减H 全组原词投影',[
        [t,c,*[num(d[k]['cells'][j][0]) for k in ['H','V','interaction','HvsNoise','VvsNoise']],interval(d['adv']['cells'][j][0]),interval(d['adv']['cells'][j][1]),interval(d['stable']['cells'][j][0])if d['stable']else '—',num(d['allProjection'][j][0])]
        for t,d in cau.items()for j,c in enumerate('ABOI')])
    z=cau['glm']
    table('GLM置换 O减A剩余 相对原差缩减 稳定组缩减',[
        [k,interval(x['remaining']),interval(x['decrease']),interval(x['stableDecrease'])if x['stableDecrease']else '—']
        for k,x in z['transfer'].items()])
    table('GLM提示V窗口 只换窗口O减A 全换留一损失O减A 去窗后剩余 单窗与余窗交互O减A',[
        [k,interval(x['only']['OvsA'][0]),interval(x['loss']['OvsA'][0]),interval(x['remaining']),interval(x['interaction']['OvsA'][0])]
        for k,x in z['windows'].items()])
    print('### 跨词族的饱和竞争预报\n')
    table('模型 端点 剂量 共同R% 分条件R% 分条件超线性 分条件超共同 赢家/总数 低领先命中',[
        [t,k,s,pct(m['common']['R'][0]),pct(v['R'][0]),interval(v['overLinear']),interval(v['overCommon']),str(v['hit'])+'/'+str(v['n']),str(v['lowHit'])+'/'+str(v['low'])]
        for t,d in metrics.items()for k,f in d['dose'].items()for s,m in f.items()for v in [m['type']]])
    table('模型 端点 剂量 事件 组 检出/发生 误报 漏报 颜色也对 F1% 达标',[
        [t,k,s,e,v['groups'],str(v['tp'])+'/'+str(v['n']),v['fp'],v['fn'],v['exact'],pct(v['f1']),'是'if v['usable']else '否']
        for t,d in metrics.items()for k,f in d['dose'].items()for s,m in f.items()if s in ['positive','negative']for e in ('flip','third')for v in [m['type'][e]]])
    table('已知自然端点分条件R% 剂量 quick族 angry族 sad族',[
        [t,s,*[pct(x['type'])for x in d[s].values()]]for t,d in diag.items()for s in ['positive','negative']])
if __name__=='__main__':lines()
