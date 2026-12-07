"""Render native group membership and the registered per-family ablation effects."""
import json
import os
from pathlib import Path

BASE=Path(__file__).resolve().parent/'result'
OUT=BASE/'colour_card_cross_layer_stable_kl_v1'


def main():
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'plot-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager
    from matplotlib.colors import TwoSlopeNorm

    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
    info=read(OUT/'conclusion.json')
    if not read(OUT/'readback.json')['all_objects_read_back']:
        raise ValueError('Expected verified stable audit')
    data=[json.loads(line) for line in (OUT/'case_results.jsonl').read_text(encoding='utf-8').splitlines()]
    groups=[g for g in read(BASE/'colour_card_paired_communities_v1/frozen-groups.json')['groups'] if g['kind']=='community']
    names=[g['id'] for g in groups]
    title={'white-1':'白色组 1','white-2':'白色组 2','gray-1':'灰色组 1','gray-2':'灰色组 2'}
    families=sorted({r['family'] for r in data})
    lookup={(r['task'],r['frame'],r['family']):r for r in data}
    fig=plt.figure(figsize=(13.2,7.9),layout='constrained',facecolor='white')
    grid=fig.add_gridspec(2,2,width_ratios=[1,.038],height_ratios=[1,2.1],hspace=.14)
    ax=fig.add_subplot(grid[0,0])
    members=np.zeros((len(groups),40),dtype=int)
    for i,g in enumerate(groups):
        for b,u in g['locations']:
            members[i,b]+=1
    ax.imshow(members,aspect='auto',cmap=matplotlib.colors.ListedColormap(['#eff1f4','#348393','#113b51']),vmin=0,vmax=2)
    for (i,j),n in np.ndenumerate(members):
        if n:
            ax.text(j,i,str(n),ha='center',va='center',color='white',fontsize=9)
    ax.set_title('四个候选组的原生 MLP 成员分布',loc='left',weight='bold',pad=10)
    ax.set_yticks(range(4),[title[g] for g in names])
    ax.set_xticks([0,5,10,15,20,25,30,35,39],['B0','B5','B10','B15','B20','B25','B30','B35','B39'])
    ax.set_xlabel('数字为该组在本层的单元数')
    heat=fig.add_subplot(grid[1,0])
    matrix=[]
    labels=[]
    for g in groups:
        key=g['id']
        for frame in (0,1):
            labels.append(f'{title[key]} · 句式 {frame+1}')
            task=key.split('-')[0]
            row=[]
            for noun in families:
                arms=lookup[task,frame,noun]['odds_kl']
                row.append(arms['control-'+key][0]-arms[key][0])
            matrix.append(row)
    lim=max(abs(x) for row in matrix for x in row)
    im=heat.imshow(matrix,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim))
    heat.set_yticks(range(len(labels)),labels)
    heat.set_xticks(range(len(families)),families,rotation=47,ha='right')
    for y in (1.5,3.5,5.5):
        heat.axhline(y,color='white',lw=2)
    heat.set_title('移除候选组相对同层对照造成的额外目标色对数胜算下降',loc='left',weight='bold',pad=10)
    heat.set_xlabel('每列一个新物名，每格一次配对比较；正值表示移除候选组造成的下降更大。')
    bar=fig.colorbar(im,cax=fig.add_subplot(grid[1,1]))
    bar.set_label('额外下降（自然对数）')
    for axis in (ax,heat):
        axis.tick_params(length=0,pad=5)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.suptitle('Qwen3-14B 读取白色与灰色色卡',fontsize=19,weight='bold')
    if info['rows']!=144:
        raise ValueError('Incomplete native panel')
    fig.savefig(OUT/'colour-card-interventions.png',dpi=165,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    main()
