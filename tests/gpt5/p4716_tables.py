from p4716_score import *
def pct(x):
    return f'{100*x[0]:.2f} [{100*x[1]:.2f}, {100*x[2]:.2f}]'
def table(tag):
    b=read(R/f'{tag}_behavior.json');z=read(R/f'{tag}_score.json')
    p=read(R/f'{tag}_profile.json')
    y=b['XY'];s=[f'## {tag}','',f"稳定异色 {y['diff']} 对，同色 {y['same']} 对，严格合格 {y['strict']} 对。无标签列表序数物名 {pct(b['plainOrder']['ordinal'])}%。",'',
    '|标签|顺排字母选名|倒排字母选名|顺排序数选名|倒排序数选名|物名差中差|颜色差中差|','|---|---|---|---|---|---|---|']
    for f in ['XY','AB']:
        q=b[f+'Order']
        s.append('|'+f+'|'+'|'.join(pct(a)for k in ['letter','ordinal']for a in q['bySwap'][k])+'|'+pct(q['did'])+'|'+pct(q['colorDID'])+'|')
    s+=['','|操作|救援 R|同排减本操作|扣均值 R|XY|YX|','|---|---|---|---|---|---|']
    for k in ['match','wrong','reverseWrong','noise','negative']:
        q=z['rescue'][k]
        s+=['|'+k+'|'+'|'.join(pct(a)for a in (q['raw'],q['advantage'],q['centered'],*q['bySwap']))+'|']
    s+=['','|响应|步长|物名|嵌入|hs8|hs14|hs14 均分供体|hs14 减均分|剩余交互 R|过门|','|---|---|---|---|---|---|---|---|---|---|']
    for k in tasks:
        for j,h in enumerate(steps):
            q=z['forecast'][k][j]
            s+=[f'|{k}|{h}|'+'|'.join(pct(q['methods'][m])for m in methods)+f"|{pct(q['adv'][2])}|{pct(q['interaction'])}|{q['passed']}|"]
    s+=['','|响应|小步预报大步|未去均值 R|去均值 R|小步 / 大步 RMS|','|---|---|---|---|---|']
    for k in tasks:
        for j,q in enumerate(z['stability'][k]):
            s+=[f"|{k}|{steps[j]} → {steps[j+1]}|{pct(q['smallToLarge'])}|{pct(q['centered'])}|{pct(q['energyRatio'])}|"]
    s+=['',f"重复中点最大差 {z['repeatMid']:.6g}，自然回放误差 RMS {p['nativeErrorRms']:.6g}。三步长二阶分子 RMS "+'、'.join(f'{v:.6g}' for v in p['secondNumeratorRms'])+'。','',
        '|步长|物序反号分量|字母序反号分量|二者共同反号分量|','|---|---|---|---|']
    for h,a in zip(steps,z['residuals']):
        s+=[f'|{h}|'+'|'.join(pct(a[k])for k in ['reverseName','reverseLetter','objectXletter'])+'|']
    s+=['','|稳定异色组|X 对 Y 目标色斜率，原始分数|为正比例 %|','|---|---|---|']
    for key,a in z['projections'].items():s+=[f"|{key}|"+', '.join(f'{x:.3f}'for x in a['net'])+'|'+pct(a['pos'])+'|']
    return '\n'.join(s)
if __name__=='__main__':
    check_write(R,1<<28)
    head='# P4716 数值附录\n\n除另注均为百分比，差值为百分点。点估计后为 98.33% 物体对重抽区间，控制三模型，不覆盖所有探索项。过门列只对 0.25 为主判。剩余交互先减供体均值再在物体间去均值。两种反号分量有重叠。比例和降误差的分母不同，基线见[报告](README.md)。'
    (R/'appendix.md').write_text('\n\n'.join([head]+[table(tag) for tag in MODELS])+'\n',encoding='utf8')
