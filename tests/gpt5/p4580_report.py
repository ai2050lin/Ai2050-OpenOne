"""Build the local P4580 review appendices and the explanatory chart."""
from p4580_trace import *
def get80(tag,f):return jsonread(B/f'{tag}{f}.json')
def pc(x):return f'{100*x:.2f}%'
def interval(x):return pc(x[0])+' ['+pc(x[1])+', '+pc(x[2])+']'
def line(*vals):return '| '+' | '.join(map(str,vals))+' |'
def head(*vals):return [line(*vals),line(*['---']*len(vals))]
def write80(file,txt):
    (ROOT80/file).write_text(chr(10).join(txt)+chr(10),encoding='utf8')
colors='黑蓝棕灰绿橙粉紫红白黄'
def build():
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    a=['# B26 单层 · 条件干预与配对区间','','以下 G 以反方向的原样输出为目标。0 表示与不动时误差相同，负值表示误差扩大。按科成簇重抽 4,000 次，95% 逐项区间。表中正反分别从受损、正常轨迹开始。','']
    ex=['# Aristida patula 的词片和分数','','第 143 种，面板 ARPA11，学名，前文强调花，标签为绿。单株用于解释，未用于选头。','']
    d=['# 上游与分头复核','','两种有符号分解各自加和到 FP32 重建的最终投影。注意力和 MLP 的次序按原模型先后。分头表每一行来自该头实际分配的 174 题，各头题目不同。','']
    graph=[];keys=names[1:]
    for f in (0,1):
        tag=['长','短'][f]
        z=get80('stats',f);s=take('score',f)
        h=take('heads',f)
        tr=get80('trace',f)
        m=get80('matched',f)
        route=get80('route',f)
        piece=get80('piece',f)['results']
        rank=z['chosen']
        need(rank==33 and z['panels']['new']['selected']==130,'layout')
        paths=[]
        for j in (0,1):
            modes=[]
            for method,offset in [('all',1),('max',29),('balanced',None),('ranked_minus_ctrl',None)]:
                q=z['panels']['new' if method=='ranked_minus_ctrl' else 'all'][method]
                modes.append([[n,*q[n][j],colors[s[568,j,offset+i].argmax()]if offset else '']for i,n in enumerate(keys)])
            modes.append([[n,*r[0],'']for n,r in zip(['当前词片','前文词片','联合','完整 hs[8]','扣除嵌入','投影 hs[8]'],piece['all']['R'][1:])])
            paths.append(modes)
        graph.append(paths)
        ex+=['### '+tag+'模板','',tk.decode(bank['sets'][f][568]['ids']).replace(chr(10),' / '),'',*head('词片','V 变化平方占比','H33 正常权重','H33 受损权重')]
        v=np.load(B/f'ledger{f}.npz')['total'][rid==568].sum(1)
        w=take('alpha',f)[568,:,33,6]
        for i,k in enumerate(plants[142]['token'][0]):ex.append(line(tk.decode([k]).replace(' ','␣'),pc(v[i]/v.sum()),pc(w[0,i]),pc(w[1,i])))
        ex+=['','权重取最后提问位置，分母含物名外全部可见位置。','',*head('方向','头','交换','首选',*colors)]
        for j in (0,1):
            for i,entry in enumerate(s[568,j]):
                ex.append(line('救援' if j==0 else '消融','全部'if i<8 else 'H'+str(h[568,j,(i-8)//7]),names[i] if i<8 else keys[(i-8)%7],colors[entry.argmax()],*[round(float(x),4)for x in entry]))
        for group in ['all','old','new']:
            t=z['panels'][group]
            a+=['### '+tag+'模板 · '+group+f" · {t['rows']} 题，H33 分到 {t['selected']} 题，覆盖 {t['selectedFamilies']} 科",'',*head('条件','指标','救援','逆向消融')]
            for k in ['all','balanced','max','max_minus_bal','max_minus_active','ranked','ranked_minus_ctrl']:
                for n,p in t[k].items():a.append(line(k,n,*map(interval,p)))
            a+=['','all 为全部头。balanced 为三个预排单头独立效应的均值。max 为逐题局部 QKV 写入变化最大头。max_minus_active 剔除重合行后与三个预排头中写入变化最大者比。ranked 为旧属长模板确定的 H33，ranked_minus_ctrl 同题减另两头均值。','']
        a+=['### '+tag+'模板 · 其他变量来源固定时的增益差','',*head('头','交换','已换入','救援','逆向消融')]
        for method,items in m['margins'].items():
            for key,r in items.items():
                for i,label in enumerate(r['bases']):a.append(line(method,key,label,*[interval(x[i])for x in r['gain']]))
        d+=['### '+tag+'模板 · 逐组分解','',*head('KV','口径','嵌入','浅注意力','浅 MLP','中注意力','中 MLP','后注意力','后 MLP')]
        for g in range(9):
            for j in (0,1):
                v=np.array(tr['gqa'])[:,g,j] if g<8 else np.array(tr['ledger'])[:,0,j]
                d.append(line(g if g<8 else '全部',['逐步归一化','固定终点分母'][j],*map(pc,v)))
        d+=['','浅为 B0–7，中为 B8–19，后为 B20–25。','',*head('头','KV','方向','全词末片写入投影',*keys)]
        for i in range(40):
            for j in (0,1):
                p=np.array(route['local'])[j,i].sum(0)
                d.append(line(i,i//5,['救援','消融'][j],pc(p[1]/p[0]),*map(pc,z['panels']['all']['heads'][j][i])))
        d+=['','### '+tag+'模板 · 新属预测的误差下降率','',*head('词片集','位置数','输入','正常 V','F−E')]
        for k0,t in piece.items():
            for n,r in zip(['位置','当前','历史','联合','hs8','hs8−嵌入','hs8 投影'],t['R']):d.append(line(k0,t['n'],n,*map(interval,r)))
    d+=['','### 输出分差预测','','00 和 11 为同模板旧属到新属，01 和 10 交叉。paired 需要受损轨迹。','',*head('训练测试','集合','输入','Q','K','V','KV','QKV','反向 V')]
    for k,r in jsonread(B/'predict.json').items():
        for mode,stats in r.items():
            for name,v in stats.items():d.append(line(k,mode,name,*map(interval,v)))
    write80('conditions.md',a);write80('example.md',ex);write80('formation.md',d)
    (ROOT80/'piece-values.html').write_text(Path(__file__).with_name('p4580_plot.html').read_text(encoding='utf8').replace('__DATA80__',json.dumps(graph,ensure_ascii=False)),encoding='utf8')
if __name__=='__main__':build()
