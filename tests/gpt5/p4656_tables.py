from p4656_stats import *
import csv
def fmt(x):return f'{x[0]:.4f} [{x[1]:.4f}, {x[2]:.4f}]' if isinstance(x,list)else str(x)
def table(cols,rows):
    return '\n'.join(['| '+' | '.join(cols.split())+' |','|'+'---|'*len(cols.split())]+['| '+' | '.join(map(fmt,r))+' |'for r in rows])
def tables(tg):
    h,p,s,r=[read(B/(tg+'_'+k+'.json'))for k in ['predictions','probe','swap','rescue']]
    parts=['## '+tg]
    for lang in languages:
        parts+=['### '+lang+' · 蓝色成本 MAE',table('输入 MAE',list(h[lang]['MAE'].items()))]
        for key,title in [('single','单词变化'),('ind_single','扣公共变化'),('ind_interaction','两词双差扣公共变化')]:
            rows=[]
            for k in blocks[1:]:
                for b in branches:
                    v=h[b+str(k)][lang][key];rows.append([k,b]+[v[u]for u in methods2])
            parts+=['### '+lang+' · '+title,table('层 分支 均值 词形 静态 hs4 hs8 B7继承 B7加预测增量',rows)]
        parts+=['### '+lang+' · 主比较的恢复率增益',table('hs8减均值 hs8减词形 hs8减B7',[[h['joint13'][lang]['single']['vs_'+k]for k in ['mean','form','copy7']]])]
        rows=[]
        for k in blocks[1:]:
            for b in branches:
                a=h[b+str(k)][lang]['energy']
                rows.append([k,b]+[round(v,5) for v in a])
        parts+=['### '+lang+' · 全水平能量分解',table('层 分支 共同 物名 问法 交互',rows)]
    rows=[]
    for k in blocks[1:]:
        for b in branches:
            a=h[b+str(k)]['align']['single']
            rows.append([k,b,*a.values()])
    parts+=['### 跨名增量的余弦',table('层 分支 同物 同色错物 优势 双侧等长优势',rows)]
    for loc in ['terminal','name']:
        for key in ['sameTail','align']:
            rows=[]
            for k in blocks:
                x=p[loc+str(k)][key]
                rows.append([k,x['actual'],x['permuted'],x['adv'],*x['objective']])
            parts+=['### 局部反传 · '+loc+' · '+key,table('层 真实 错配 真实减错配 蓝 白 红 绿',rows)]
    parts+=['### 单词传播与段首残差交换','列名中的 0 表示 The ↔ Its，1 表示 typical ↔ usual。优势为改词位减其后位置的恢复率。',
        table('指标_语言_词位_块 改词位 其后位置 联合 直接相加 优势',[[k,*x['R'],x['adv']]for k,x in s.items()])]
    for k,x in r.items():
        parts+=['### 探索性救援 · '+k+' · 擦除 RMS '+str(round(x['erase'],5)),
            table('条件 恢复率 剩余RMS',[[k0,a,round(x['rms'][k0],5)]for k0,a in x['R'].items()]),
            table('配对比较 恢复率差',[[k0,x[k0]]for k0 in ['alias_wrong','alias_sameNorm','alias_mean','hs8_mean','hs8_form','hs8_alias']])]
    return '\n\n'.join(parts)
def export(tg):
    panel=read(B/(tg+'.json'));y=np.load(B/(tg[0]+'2/y.npy')).astype(float)
    W=np.load(B/(tg+'_W.npy'))
    pred=W@(-margin(y[:90]).T)[None,:,:,None]
    pos=np.load(B/(tg[0]+'2/movement.npz'))
    with (B/(tg+'_items.csv')).open('w',encoding='utf-8-sig',newline='')as h:
        w=csv.writer(h);w.writerow(['item','block','name','matched_other','prompt','frame','gold','winner','cost',*methods,'edge_from','edge_to',*[f'hs{k}_is_relative'for k in [0,4,8,14,20,26,32,40]]])
        for j in range(76):
            i=j%38;lang=j//38;v=ds[i];idx=j+90
            for a,(u,b) in enumerate(edges):
                w.writerow([v['a'],v['block'],qual['items'][v['a']]['names'][lang],qual['items'][ds[i^1]['a']]['names'][lang],
                   panel[idx*4+a]['text'].replace('\n',' / '),'F'+format(a,'02b'),colors[v['gold']],colors[y[idx,a].argmax()],-margin(y[idx,a]),*pred[:,a,j,0],
                   u,b,*[pos[str(k)][idx,a,3]for k in [0,4,8,14,20,26,32,40]]])
if __name__=='__main__':
    for t in tags:export(t)
    (B/'tables.md').write_text('# P4656 复算明细\n\n13 组等权，5000 次块重采样。中括号为逐项 95% 区间，未校正多重比较。错配梯度有跨组依赖，区间仅作描述。覆盖末两词，语言指物名。sameTail 是同问换同色物减同物单换问词，align 是同物中文名减同色错物中文名。\n\n'+'\n\n'.join(map(tables,tags))+'\n','utf8')
