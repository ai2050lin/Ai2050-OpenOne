from p4654_plot import *
def band(v):return '%.3f [%.3f, %.3f]'%tuple(v)
def main():
    lines=['# P4654　原模型四格与外接读出复核表','区间按 13 个不重复物体块等权重抽 5000 次。严格计数仅 10 块，未作总体推断。干预恢复 R 以原受体变化为零预测，负值表示未换表现更好。']
    fig,ax=plt.subplots(1,2,figsize=(12,4.7));fig.subplots_adjust(left=.07,right=.97,top=.73,bottom=.23,wspace=.2)
    fig.set_facecolor('#f4f7fa')
    fig.text(.035,.9,'换前缀与问尾，反传方向在哪些层开始分开？',fontsize=18,weight='bold')
    fig.text(.035,.807,'最后提问位置   /   固定十一色竞争权重后，两问法的梯度距离（1 − 余弦）',fontsize=11)
    for j,tag in enumerate(tags):
        def get(k):return read(B/(tag+'_'+k+'.json'))
        paths=get('paths');ad=get('adjoint');re=get('reuse')['margin_gain'];win=get('interval')
        lines+=['','## '+['Qwen3-14B','GLM-4-9B-Chat-HF'][j],'','### 名段反传与竞争','',
            '|交换因素|名段 hs8 余弦|名段 D 余弦|完整 W 余弦|W 输入项|W 下游项|固定竞争权重后的 D 距离|仅换竞争权重的 D 距离|','|---|---|---|---|---|---|---|---|']
        for k,v in paths['natural'].items():
            lines.append('|'+k+'|'+'|'.join(band(v[x])for x in ['name8','Dname','Wcos','Winput','Wdown'])+'|'+'|'.join(band(ad['Dname'][k][x])for x in ['fixedB','fixedJ'])+'|')
        lines+=['','### 未学习，原问与完整改写双向干预','',
            '|层与来源|蓝色领先 R|平滑分差 R|D 方向 R 同样截断|D 方向 R 自然参考|','|---|---|---|---|---|']
        for k,v in paths['clamp'].items():lines.append('|'+k+'|'+'|'.join(band(v[x][y])for x,y in [('blue','restore'),('f','restore'),('Dname','restore'),('Dname','natural')])+'|')
        lines+=['','### 更新前后增益变化，原问接受不同来源','',
            '|层与供体|Q|K|V|KV|QKV|Q 与 KV 单换和|','|---|---|---|---|---|---|---|']
        for k,v in re.items():lines.append('|'+k+'|'+'|'.join(band(v[x]['R']) if x in v else '未测' for x in ['q','k','v','kv','qkv','sum'])+'|')
        lines+=['','### 外接读出，区间只预测两条新组合，强度再复查四问','',
            '|成本输入|38 目标成本 MAE|最强对手命中率|预报可行|实为空|漏报|单向通过|新组合双向|全部双向|','|---|---|---|---|---|---|---|---|---|']
        for k,v in list(win.items())[1:]:
            lines.append('|'+k+'|'+'|'.join(band(v[x])if x in v else '无预测' for x in ['costMAE','opponent'])+'|'+'|'.join(str(v[x])for x in ['predict','false','miss','single','pair','fullPair'])+'|')
        a=ax[j];a.set_axisbelow(True);a.grid(axis='y',color='#dfebef');a.tick_params(length=0,pad=6)
        a.set_title(['Qwen3-14B','GLM-4-9B'][j],loc='left',fontsize=12,fontweight='bold')
        h=[40,36,32,26,20,14,8,4,0]
        a.set(xticks=np.arange(len(h)),xticklabels=h,ylim=(-.02,1.08),yticks=np.arange(0,1.1,.2))
        for k,ink,text in zip(['prefix','tail','both'],inks+['#cb6827'],['换前缀','换问尾','都换']):
            vs=[ad[str(i)+'end'][k]['fixedB'][0]for i in h]
            a.plot(vs,marker='o',ms=4,lw=2,color=ink,label=text)
        a.legend(loc='upper left',frameon=False,fontsize=9)
    fig.text(.035,.072,'横轴按反传从 hs40 排到 hs0，点间距离不表示层数。只记录选定深度，曲线不能独立定位哪一层具有因果责任。',fontsize=10)
    fig.savefig(B/'backward.png',dpi=120);plt.close(fig)
    (B/'tables.md').write_text('\n'.join(lines)+'\n','utf8')
if __name__=='__main__':main()
