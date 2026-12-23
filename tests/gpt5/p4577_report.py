"""Local research figures. No desktop dependencies, no remote requests."""
from p4577_base import *
import csv,html
def render():
    ensure()
    keys=['K','V','A','KV','newline','rest','final','last','prior','late','span']
    paths=[jsonread(A/f'paths{j}.json') for j in range(2)]
    w=[jsonread(A/f'write{j}.json')for j in range(2)]
    data=[[[[paths[j]['groups'][g]['arms'][k][d]['g']for k in keys]for d in (0,1)]for j in (0,1)]for g in ['new','old']]
    fragment=Path(__file__).with_name('p4577_plot.html').read_text(encoding='utf8')
    fragment=fragment.replace('__PLOT77__',json.dumps(data,separators=(',',':'),allow_nan=False))
    (HOME/'mid-name-reading.html').write_text(fragment,encoding='utf8')
    with (A/'effects.csv').open('w',encoding='utf-8-sig',newline='')as f:
        wr=csv.writer(f)
        wr.writerow(['template','genera','direction','arm','G','low','high','projection','power','correct','changed','target_top1'])
        for j,p in enumerate(paths):
            for g in splits:
                for name in ARMS:
                    for d,dir in enumerate(['restore','reverse']):
                        a=p['groups'][g]['arms'][name][d]
                        wr.writerow([['long','short'][j],g,dir,name,*a['g'],a['proj'][0],a['power'][0],a['hit'],a['flip'],a['target']])
    colors='黑 蓝 棕 灰 绿 橙 粉 紫 红 白 黄'.split()
    with (A/'by_item.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['code','genus','family','name','form','focus','template','gold','F','E','K','V','KV','newline','rest','late','span','block_on_F','squared_gap','KV_error','late_error'])
        for j in [0,1]:
            raw=np.load(D77/f'score_{j}.npy')
            s=center11(raw.astype(float));p=raw.argmax(-1)
            for i,z in enumerate(p):
                meta=plants[i//4]
                val=[colors[z[1,0]],colors[z[0,0]]]+[colors[z[0,ARMS.index(k)]]for k in ['K','V','KV','newline','rest','late','span']]+[colors[z[1,-1]]]
                wr.writerow([meta['id'],meta['genus'],meta['family'],meta['names'][i//2%2],i//2%2,i%2,j,colors[meta['gold']],*val,
                   *mse(s[i,0,[0,5,2]]-s[i,1,0])])
    cells=[]
    kernel=jsonread(A/'input.json')
    for g in ['old','new']:
        for j in [0,1]:
            t=paths[j]
            title=('旧属 142 种'if g=='old'else '新属 438 种')+' · '+('新模板'if j else '旧模板')
            out=['### '+title,'','| 接回的物名信息 | hs[9] | hs[12] | hs[16] | hs[20] | hs[28] | hs[40] | 最终花色 |','|---|---:|---:|---:|---:|---:|---:|---:|']
            for name,k in zip(['仅 K','仅 V','K 与 V','换行读 K 与 V','其余六处读 K 与 V','从 B20 起','从 B8 起'],['K','V','KV','newline','rest','late','span']):
                vals=[t['chains'][str(l)][g]['all'][0][ARMS.index(k)]for l in [8,11,15,19,27,39]]
                vals.append(t['groups'][g]['arms'][k][0]['g'][0])
                out.append('| '+name+' | '+' | '.join(f'{v*100:.2f}%'for v in vals)+' |')
            out.extend(['','七处查询的物名写入差平方和分布。逐层按 5120 维 O 投影后的平方范数求和。','',
                       '| 层 | 换行 | Typ | ical | flower | color | 冒号 | 引号 |','|---|---:|---:|---:|---:|---:|---:|---:|'])
            weights=np.array(w[j][g]['weight'])
            for l,v in zip([f'B{k}'for k in range(8,20)]+['总计'],[*weights,weights.sum(0)]):
                out.append('| '+l+' | '+' | '.join(f'{x*100:.2f}%'for x in v)+' |')
            cells.append('\n'.join(out))
    (HOME/'layers.md').write_text('# 七处提问如何读取完整物名\n\n每种干预列出七个位置相对正常状态的误差下降率。最终花色列比较末位的 11 色分数。两类指标分母不同。B8–19 操作在 B20 后停止，临时接回的物名随后仍沿用受损路径。数值负表示变差。\n\n'+'\n\n'.join(cells)+'\n',encoding='utf8')
if __name__=='__main__':render()
