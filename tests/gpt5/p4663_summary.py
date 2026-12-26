from p4663_figures import plt,np,B,read,annotate,ink,titles,colors
from p4663_panel import write,ROOT,sha
from pathlib import Path

def finish():
    figure,ax=plt.subplots(figsize=(10.5,5.55))
    figure.subplots_adjust(left=.255,right=.91,top=.73,bottom=.16)
    annotate(figure,'物名 V 受扰后，恢复哪些位置能找回颜色分差？','B8–12 换成跨类同色物体的 V，逐项恢复原值。条长为目标色对十个竞争色的平均 RMS 误差降幅。')
    keys=['both','bothAll','last','name','question']
    labels=['B13 末位 · 4 头与 128 单元','B13 末位 · 全部新增写入','hs[14] · 提问末位完整状态','hs[14] · 全部物名位置','hs[14] · 全部非物名位置']
    d=read(B/'design.json')
    subset=~np.isin(d['donors'],d['discovery'])
    extra={}
    for j,tag in enumerate(['qwen','glm']):
        result=read(B/(tag+'_rescue.json'))['usual']
        m=np.load(B/(tag+'_metrics.npz'))
        extra[tag]={}
        for k in ['B8_{}_V','{}']:
            adv=m[k.format('other')+'_margin'][:,1]-m[k.format('same')+'_margin'][:,1]
            extra[tag][k]=[int(subset.sum()),float(adv[:,subset].mean()),float(adv[:,~subset].mean())]
        y=np.arange(len(keys))+.155*(2*j-1)
        values=[100*result[k]['recovery'] for k in keys]
        ax.barh(y,values,height=.26,color=colors[j],label=titles[j])
        for pos,v in zip(y,values):ax.text(v+1,pos,f'{v:.1f}%',va='center',color=ink)
    ax.set_xlim(0,77)
    ax.set_ylim(4.6,-.6)
    ax.set_yticks(range(len(keys)),labels)
    ax.set_xticks(range(0,71,10),[str(i)+'%' for i in range(0,71,10)])
    ax.tick_params(length=0,pad=7)
    ax.legend(loc='lower left',bbox_to_anchor=(-.01,1.01),ncol=2,frameon=False)
    ax.grid(axis='x',color='#e3e8ec')
    ax.set_axisbelow(True)
    for side in ax.spines.values():side.set_visible(False)
    figure.text(.04,.035,'新问法 · 每模型 38 个目标 × 两种物名。各行从相同受扰状态独立恢复，百分比不可相加。',color=ink,fontsize=10)
    figure.savefig(B/'rescue.png',dpi=140)
    plt.close(figure)
    write(B/'discovery_overlap.json',extra)
    paths=[p for p in B.rglob('*') if p.is_file() and p!=B/'final.json']
    paths.extend(sorted(Path(__file__).parent.glob('p4663_*.py')))
    write(B/'final.json',dict(files={str(f.relative_to(ROOT)):sha(f) for f in paths}))
if __name__=='__main__':finish()
