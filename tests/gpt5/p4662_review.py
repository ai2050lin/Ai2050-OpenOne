"""Re-evaluate original P4662 estimand using scalar edges, not advanced indexing."""
from p4662_atlas import out,save,read,sha,root,check_write
import numpy as np
from pathlib import Path
import os,csv
check_write(out,32<<20)
os.environ['MPLCONFIGDIR']=str(root/'tests/gpt5_temp/p4662_mpl')
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams['axes.unicode_minus']=False
s=read(out/'index.json')
items=s['items']
c={int(i):u for i,u in s['strict'].items()}
idx=sorted(c)
assert all(i^1 in c for i in idx) and len(idx)==38
results=read(out/'summary.json')
maps=np.load(out/'maps.npz')
allseries=[]
metrics={}
for r in ('strict','raw'):
    for tag in ('qwen','glm'):
        mat=maps[tag][int(r=='raw')]
        assert np.max(abs(mat-mat.swapaxes(-1,-2)))<1e-10 and np.max(abs(np.diagonal(mat,axis1=-1,axis2=-2)-1))<1e-10
        for l,lg in enumerate(['en','zh']):
            name=tag+'_'+lg+'_'+r
            data=[]
            for i in idx:
                z=mat[l,:,:,i,i^1]-sum(mat[l,:,:,i,j] for j in c[i])/len(c[i])
                data.append(z.mean(0))
                for t,row in enumerate(z):allseries.append([name,i,i^1,t,len(c[i]),items[i]['names'][1],*row])
            d=np.stack(data)
            assert np.allclose(d.mean(0),results[tag][lg+'_'+r]['mean'],atol=1e-10)
            D=d.reshape(19,2,6).mean(1)
            metrics[name]=dict(input_vs_B13_rho=float(spearmanr(D[:,0],D[:,-1]).statistic),
                positive_pairs=(D>0).sum(0).tolist(),mean=D.mean(0).tolist(),pairs=D.tolist(),
                tomato=d[idx.index(12)].tolist())
            print(name,'rho',round(metrics[name]['input_vs_B13_rho'],3),'positive',(D>0).sum(0),'tomato',d[idx.index(12),[0,-1]].round(3))
with (out/'edges.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['condition','i','mate','prompt','n_controls','name',*s['keys']]);w.writerows(allseries)
save(out/'pairs_summary.json',metrics)
labels=[' / '.join(items[k]['names'][1] for k in [i,i^1]) for i in idx[::2]]
cmap=LinearSegmentedColormap.from_list('signed',['#9f421f','#f8e1cb','#f6f8f9','#a4e1dc','#006266'])
for r in ('strict','raw'):
    fig,axes=plt.subplots(1,4,figsize=(13.2,8.6))
    fig.subplots_adjust(left=.175,right=.982,top=.795,bottom=.134,wspace=.08)
    fig.text(.035,.939,'同色物体中，同类搭档比跨类参照更接近吗？',fontsize=19,weight='bold',color='#123249')
    fig.text(.035,.902,'19 对物体  /  每行平均两个方向和两种英文问法  /  '+('按物名语言和问法扣除 331 个候选的均值' if r=='strict' else '原向量，不扣除均值')+'  /  数值为余弦差',fontsize=12,color='#425969')
    for j,(ax,t,lg) in enumerate(zip(axes,['qwen','qwen','glm','glm'],['en','zh']*2)):
        d=metrics[t+'_'+lg+'_'+r]
        x=np.vstack([d['pairs'],d['mean']])[:,[0,2,4,5]]
        im=ax.imshow(x,cmap=cmap,vmin=-.8,vmax=.8,aspect='auto')
        ax.set_title(('Qwen3-14B' if t=='qwen' else 'GLM4-9B')+' · '+('英文名' if lg=='en' else '中文名'),fontsize=12,pad=10,color='#133550',weight='bold')
        ax.set_xticks(range(4),['输入','物名\nB4–7','问尾\nB4–7','问尾\nB13'],fontsize=10)
        ax.xaxis.tick_top()
        ax.set_yticks(range(20),labels+['全部均值'] if j==0 else ['']*20,fontsize=10)
        ax.tick_params(length=0,pad=6)
        for spine in ax.spines.values():spine.set_visible(False)
        for (i,k),v in np.ndenumerate(x):
            num=f'{v:.2f}' if abs(v)>=.005 else '0.00'
            ax.text(k,i,num,ha='center',va='center',color='#ffffff' if abs(v)>.60 else '#112e40',fontsize=9.5,weight='bold' if i==19 else 'normal')
        ax.axhline(18.5,color='#304858',lw=1.3)
    cb=fig.colorbar(im,cax=fig.add_axes([.18,.068,.38,.015]),orientation='horizontal',extend='both')
    cb.outline.set_visible(False);cb.set_ticks([-.8,-.4,0,.4,.8]);cb.ax.tick_params(length=0)
    fig.text(.612,.07,'负值  跨类更近      0  无差异      正值  同类更近',color='#25425a',fontsize=11)
    fig.text(.035,.009,'P4662   /   P4660 自然状态复算。B4–7 为四块总增量，B13 为单块写入。各列对应不同位置或计算量，不能读成同一路由的增益。',fontsize=10,color='#425969')
    fig.savefig(out/(r+'.png'),dpi=140);plt.close(fig)
save(out/'review.json',dict(script=sha(Path(__file__)),files={k:sha(out/k)for k in ['edges.csv','pairs_summary.json','raw.png','strict.png','audit.json']}))
