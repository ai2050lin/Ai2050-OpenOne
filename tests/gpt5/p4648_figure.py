"""Build the P4648 report figure from audited scores and the fixed Vachellia example."""
from p4648_base import *
import os
os.environ['MPLCONFIGDIR'] = str(ROOT/'tests/gpt5_temp'/'p4648_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties

def draw():
    check_write(X, 1<<25)
    font=Path(r'C:\Windows\Fonts\msyh.ttc')
    if font.exists():
        fontManager.addfont(font)
        plt.rcParams['font.family']=FontProperties(fname=font).get_name()
    else:
        raise RuntimeError('Chinese chart font not found')
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'axes.unicode_minus':False,'font.size':10})
    models=['qwen','glm']
    colors=['#136e71','#a64d2d']
    fig, axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    score=[read(X/(m+'.json')) for m in models]
    keys=[('D','zd','原问 · 同供体'),('D','wrong','原问 · 错配 K'),('D','sign','原问 · 符号对照'),
          ('E','zd','新问 · 沿用原问 z'),('E','ze','新问 · 仅用新问树边')]
    x=np.arange(len(keys))
    for k,(m,c,p) in enumerate(zip(models,colors,score)):
        v=np.array([p[f]['conditions'][op]['gain'] for f,op,_ in keys])*100
        axes[0].errorbar(v[:,0], x+.15*(2*k-1),xerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],
            fmt='o',capsize=3,color=c,label=['Qwen3-14B','GLM-4-9B'][k])
    axes[0].set(yticks=x,yticklabels=[k[2] for k in keys],xlabel='相对零效应的均方误差降幅（%）',
                title='1,150 条未测配对')
    axes[0].invert_yaxis()
    axes[0].axvline(0,c='#697177',lw=.8)
    axes[0].legend(loc='best',frameon=False)
    panel=read(X/'panel.json')
    rows=panel['rows']
    for k,(model,color) in enumerate(zip(models,colors)):
        p=valid48(model)
        pred=np.load(p/'pred.npz')
        a,b=pred['chords'][:,:2].T
        ii=next(i for i,(a0,b0) in enumerate(zip(a,b)) if rows[a0]['names'][0]=='Vachellia schottii' and rows[b0]['names'][0]=='Vachellia davyi')
        u,v=a[ii],b[ii]
        dat=centre(np.load(p/'test.npz')['D'].astype(float))[ii]
        h=dat[:,1]-dat[:,0]
        chosen=[(h[0]-h[1])/2,pred['zd'][v]-pred['zd'][u],pred['D_h14'][ii,3]-pred['D_h14'][ii,2]]
        lead=[row[10]-row[9] for row in chosen]
        axes[1].scatter(lead,np.arange(3)+.15*(2*k-1),color=color,s=42,marker='o' if k==0 else 'D')
        for i,num in enumerate(lead):
            axes[1].annotate(f'{num:+.3f}',(num,i+.15*(2*k-1)),xytext=(5,0),textcoords='offset points',va='center',color=color)
    axes[1].set(yticks=np.arange(3),yticklabels=['新边实测','旧树边推算','hs[14] 前瞻'],
                xlabel='双向变化半差投影到「黄减白」',title='同属新配对 · schottii ← davyi')
    axes[1].invert_yaxis()
    axes[1].axvline(0,c='#697177',lw=.8)
    axes[1].margins(x=.33,y=.2)
    fig.savefig(X/'unseen-pairs.png',dpi=180)
    plt.close(fig)
if __name__=='__main__':
    draw()

