from p4725_score import *
lines=[]
def table(title,head,rows):
    lines.extend(['### '+title,'','|'+head+'|','|'+'---|'*(1+head.count('|'))])
    lines.extend('|'+'|'.join(map(str,row))+'|'for row in rows)
    lines.append('')
def compact(v,m=1):
    return ' / '.join(f'{x*m:.4f}'for x in v)
def interval(v,m=100):
    return f'{v[0]*m:+.4f} [{v[1]*m:+.4f}, {v[2]*m:+.4f}]'
for tag in MODELS:
    d=R/tag;a=read(d/'results.json');r=a['main'];stats=read(d/'eligibility.json')['stats']
    table(tag+' 同属花色资格','分组|对数|学名对/总|俗名对/总|仅属对/总|空名对/总|双名四答全对株数|且仅属两答均错|八答全对的对号',[[n,p['pairs'],*[str(p[k])+'/'+str(4*p['pairs'])for k in ['latin','alias','genus','blank']],p['both0']+p['both1'],p['except0']+p['except1'],p['qualified']]for n,p in stats.items()if n!='bridge'])
    table(tag+' 各条件 R，花色 / 花季，百分数','条件|新属学名104|新属俗名104|旧属16|双属性84',[[arm,*[compact(a[k]['R'][i],100)for k in ['main','alias','repeat','bridge']]]for i,arm in enumerate(arms)if arm!= 'altD']+[['altD',*[compact(a[k]['R'][19],100)for k in ['main','alias','repeat']],'缺测']])
    table(tag+' 上下文和读出交叉，Up 优势百分点','写入残差|写入注意力|接收|评分|平均|句式一|句式二',[[*['季'if x else '色'for x in index],*[round(100*np.array(v)[index],3)for v in [r['cube'],*r['perFrame']]]]for index in itertools.product(range(2),repeat=4)])
    table(tag+' 花色减花季优势变化，百分点','因素|估计及区间',[[key,interval(x)]for key,x in zip(['来源','接收','评分','来源内残差（探索）','来源内注意力（探索）'],r['interval'])])
    b=read(d/'diagnostics.json')
    table(tag+' 补充，逐对重抽95%未校正，百分点','对比|花色|花季|正值对数 色/季',[[n,*[interval(x)for x in v],b['positivePairs'][i]] for i,(n,v)in enumerate(zip(b['names'],b['interval95']))])
    table(tag+' 预报误差与赢家，主面板每属性416道，每项四次干预','属性|输入|自然RMSE|正反半差RMSE|自然命中率|首两名差MAE|实翻|命中|误报|漏报|还猜中新赢家|低领先实翻/命中/误报',[[q,k,*[round(x,5)for x in [*m['rmse'],m['accuracy'],m['gapMAE']]],*[m['flip'][s] for s in ['actual','tp','fp','fn','correctNew']],[m['low'][s]for s in ['actual','tp','fp']]]for q,p in zip(['花色','花季'],r['pred'])for k,m in p.items()])
    table(tag+' 花色基线 MSE 减 hs14 MSE，18 项校正','基线|自然55分差|方向55分差（乘10000）',[[k,interval(m['improvement'][0],1),interval(m['improvement'][1],1e4)]for k,m in r['pred'][0].items()if 'improvement'in m])
    table(tag+' 早期状态的误差拆分，花色','输入|两物共同 RMSE|个体偏差 RMSE',[[k,round(x,5),round(y,5)]for k,(x,y)in b['split'].items()])
    table(tag+' 原生方向和抵消，花色 / 花季','层|投影前余弦|投影后余弦|负夹角余弦比例|抵消指数|G对d|U对d|d跨问',[[k,*[compact(r['geo'][name][k])for name in ['pre','post','negative','loss','gd','ud','dd']]]for k in range(len(r['geo']['pre']))])
    table(tag+' 补充输出账本','任务|对齐项|响应大小项|合计|原幅两路抵消|联合余量比|垂直/原方向响应能量|插值保真|消差RMS|两路余弦',[[k,*[round(x,6)for x in v.values()]]for k,v in zip(['花色','花季'],read(d/'ledger.json'))])
(R/'tables.md').write_text('\n'.join(lines),'utf8')
