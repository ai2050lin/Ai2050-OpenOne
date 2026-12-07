"""Render archived source decomposition and same-noun behavioral competition."""
import json
import os
from pathlib import Path
import tempfile

ROOT=Path(__file__).resolve().parent
RESULT=ROOT/'result'


def draw():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np

    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
    load=lambda p:json.loads(p.read_text(encoding='utf-8'))
    study=RESULT/'colour_source_fallible_card_v1'
    record=Path(load(study/'run-location.json')['record'])
    work=Path(load(record/'review.json')['scratch'])
    rows=[json.loads(l) for l in (work/'case_results.jsonl').read_text(encoding='utf-8').splitlines()]
    panel={(r['family'],r['frame']):r for r in rows if r['arm']=='conflict'}
    families=sorted({f for f,j in panel})
    if len(families)!=48 or len(panel)!=96:
        raise ValueError('Expected the approved research panel')
    fig,(ax,h)=plt.subplots(1,2,figsize=(11.8,5.5),gridspec_kw={'width_ratios':[1.15,1]},layout='constrained')
    ax.axvspan(-2,2,color='#e2e8ec',zorder=0)
    ax.axhspan(-2,2,color='#e2e8ec',zorder=0)
    ax.add_patch(plt.Rectangle((-2,-2),4,4,facecolor='#c0d4db',edgecolor='#718f99',lw=.8))
    cats=[('#607788','均未入窗'),('#be581f','仅问法一入窗'),('#19765d','仅问法二入窗'),('#862b48','两式均入窗')]
    for idx,(color,label) in enumerate(cats):
        coords=[]
        for family in families:
            one,two=(panel[family,j]['clean'] for j in (0,1))
            if int(one['near'])+2*int(two['near'])==idx:
                coords.append((one['white_minus_gray'],two['white_minus_gray']))
        xx,yy=zip(*coords) if coords else ([],[])
        ax.scatter(xx,yy,s=38 if idx else 30,c=color,alpha=.88,edgecolors='white',linewidths=.5,label=f'{label} ({len(xx)})')
    ax.axhline(0,lw=.55,c='#555',zorder=0)
    ax.axvline(0,lw=.55,c='#555',zorder=0)
    ax.legend(loc='upper left',fontsize=8,frameon=False)
    ax.set_title('同一物名遇到灰色报告',loc='left',weight='bold')
    ax.set_xlabel('问法一 · 白对灰的对数胜算')
    ax.set_ylabel('问法二 · 白对灰的对数胜算')
    ax.text(0,-.18,'每点一个物名。灰带显示 ±2 的分差窗口。\n点的颜色还计入首选词和概率门槛。',transform=ax.transAxes,fontsize=9)
    fact=load(RESULT/'white_source_read_write_factor_v1/conclusion.json')['groups']
    pairs=['recall-copy','copy-foil','copy-shape']
    names=['shared-1','shared-2','shared-3','recall-4','recall-5','recall-6','copy-7','copy-8','copy-9']
    vals=[[np.median([fact[p][n]['cells'][c]['median_sensitivity_fraction'] for c in ('fit0','fit1','eval0','eval1')]) for p in pairs] for n in names]
    h.imshow(vals,cmap='YlGnBu',vmin=0,vmax=1,aspect='auto')
    for i,row in enumerate(vals):
        for j,v in enumerate(row):
            h.text(j,i,f'{v:.0%}',ha='center',va='center',color='white' if v>.63 else '#17252f')
    h.set_xticks(range(3),['回忆白 / 抄白','抄白 / 抄灰','抄白 / 问形状'])
    h.set_yticks(range(9),names)
    h.set_title('旧开放原场 · 下游读出变化的占比',loc='left',weight='bold')
    h.text(0,-.12,'按组员的绝对分解项计算。格内为两种问法、\n两组物名共四个格中位数的中位数。',transform=h.transAxes,fontsize=9)
    for axis in (ax,h):
        for side in ('top','right'):
            axis.spines[side].set_visible(False)
    fig.savefig(study/'colour-source-evidence.png',dpi=160,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='colour-figure-',dir=ROOT.parent/'gpt5_temp') as tmp:
        os.environ['MPLCONFIGDIR']=tmp
        draw()
