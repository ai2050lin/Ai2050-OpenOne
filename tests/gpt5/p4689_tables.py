"""Companion tables for the local record."""
from p4689_review import *
def generate():
    a=['主表按实际前两名的顺序计算，单位为十一色候选分数差。正收益为基线误差减联合误差，括号内为95%区间。赢家列依次为仅均值、未校准加残差、联合。','',
        '|模型 / 材料 / 问法|联合 MAE|胜均值|胜未校准|赢家命中 / 总题数|自身首二差 MAE|55对 MAE|','|---|---:|---:|---:|---:|---:|---:|']
    b=['换问法翻转。严格命中要求真实变化且两端颜色都对。','',
        '|模型 / 材料 / 问法|检出 / 实变|误报 / 稳定|漏报|严格命中|误报时原赢家已错|新赢家错且不在实测前二 / 全部错|','|---|---:|---:|---:|---:|---:|---:|']
    c=['新类反事实。每格为实际翻转数 / 检出 / 误报 / 两端颜色严格命中。各列分母128。','',
        '|模型 / 问法|物名V归零|物名V九折|物名V加一成|固定共同方向|','|---|---:|---:|---:|---:|']
    for tag in models:
        for field in ['food','plant']:
            data=read(B/f'{tag}_{field}.json')
            third=read(B/f'{tag}_{field}_third.json')
            for f in '12':
                r=data[f]
                label=tag+' / '+('新类'if field=='food'else'跨科')+' / '+f
                m=r['metrics'];x=m['14'];t=third[f]
                def gain(k):
                    v,l,h=r['gain'][k]['error']
                    return f'{v:.3f} ({l:.3f}, {h:.3f})'
                a.append(f"|{label}|{x['mae']:.3f}|{gain('mean')}|{gain('raw')}|{m['mean']['hits']}、{m['raw']['hits']}、{x['hits']} / {x['n']}|{x['gapMAE']:.3f}|{x['pairMAE']:.3f}|")
                h=r['flips']['wording']['14']
                b.append(f"|{label}|{h['tp']}/{t['real']}|{h['fp']}/{h['fp']+h['tn']}|{h['fn']}|{h['exactFlip']}|{t['fpInitialWrong']}|{t['wrongOther']}/{t['wrong']}|")
                if field=='food':
                    def arm(k):
                        v=r['flips'][k]['14']
                        return f"{v['tp']+v['fn']}/{v['tp']}/{v['fp']}/{v['exactFlip']}"
                    c.append('|'+label+'|'+'|'.join(arm(k)for k in ['zero','low','high','on'])+'|')
    return '\n'.join(a+['']+b+['']+c)
if __name__=='__main__':print(generate())
