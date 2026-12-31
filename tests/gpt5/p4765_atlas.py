"""Append a distinct release to the native registry. Original unit, group and block identities are immutable."""
from p4765_score import *
from p4765_lookup import lookup
import csv
titles={'qwen':'Qwen3-14B · 三单元 Up 来源','glm':'GLM-4-9B · 首选与竞争词','llama':'Llama-3.1-8B · 指令与格式'}
labels=dict(natural='原文命中 / 未中',word='词题正确 / 错误',color='颜色正确 / 错误',wordRole='复制 / 近义',colorRole='原色 / 终色')
def signs(t):
    v=dict(np.load(t.d/'sources.npz'))
    out={};z=t.raw['34'];up=z['up'];scale=v['B34_scale'][:,0]
    sub=(v['B29_selected']+v['B32_selected'])*scale[:,None]
    for k in sorted(set(r['answer']for r in t.rows if r['task']=='color'))+['ALL']:
        u=np.asarray([j for j,r in enumerate(t.rows)if r['task']=='color'and (k=='ALL'or r['answer']==k)and t.hit[j,0]and t.good[j]])
        rec=out[k]=dict(n=len(u))
        for j,unit in enumerate(t.units):
            a=up[0,u,j];b=up[t.ix('heads'),u,j]
            direct=a-sub[u,j]
            rec[unit]=dict(positive=int((a>0).sum()),negative=int((a<0).sum()),mean=float(a.mean()),directFlip=int((a*direct<0).sum()),
                 headFlip=int((a*b<0).sum()),ctrlFlip=int((a*up[t.ix('headsCtrl'),u,j]<0).sum()),positiveIndirect=int(((a>0)&(direct>0)&(b<0)).sum()),
                 singleDrop=float(t.m['u'+str(j)][u].mean()),soloChanged=int((t.win[u,t.ix('u'+str(j))]!=t.base[u]).sum()))
    return out
def publish(t,writer):
    k=t.k;d=t.d;r=read(R/f'{k}_report.json');x=read(R/f'{k}_diagnostics.json')
    old=base/'p4764'/f'{k}.json';prior=read(old);gid=prior['parent']['group']
    groups=prior['groups'];nodes={}
    for key,ent in prior['nodes'].items():
        item=nodes[key]={j:v for j,v in ent.items()if j!='heldContexts'}
        if key in t.units:
            item['activation']={a:g['native'][key]for a,g in r['full'].items() if 'native'in g}
            if t.q:
                item['signedPaths']={a:b[key]for a,b in r['projection']['sources'].items()}
                item['byUpSign']=x['signs'][key]
    assert sorted(groups[gid]['ids'])==sorted(t.units)
    arms={g['arm'] for g in groups.values()}
    if t.q:arms.update(['u0','u1','u2','up','gate','headUp','mlpUp','ctrlUp'])
    links={}
    for arm in sorted(arms):
        links[arm]={a:{v:g['arms'][arm][v]for v in ['hits','lost','gained','second','third','mrr','kl']}for a,g in r['full'].items()if g['n']}
    db=dict(schema='native-1.3',model=k,snapshot=prior['snapshot'],run=f'P4765/{k}/'+sha(d/'plan.json')[:16],
        scope=prior['scope'],arms=t.arms,groups=groups,nodes=nodes,links=links,
        parent=dict(sha=sha(old),release='p4764',group=gid),pairs={n:v.tolist()for n,v in t.pairs.items()},
        legend=['id','token','originalTopLogP','originalSecondLogP','referenceLogP','alternativeLogP','referenceRank','originalSecondRank','entropy','KL'],
        activation=['mean','numberPositive'],verdict=r['verdict'],
        evidence=dict(root=R.relative_to(ROOT).as_posix(),scores=sha(d/'scores.npz'),pairs=sha(d/'freeze.json'),report=sha(R/f'{k}_report.json'),
            cases=sha(R/'case_results.jsonl'),diagnostics=sha(R/f'{k}_diagnostics.json')))
    notes=['# '+titles[k],'',db['run']+' · 原生编号从 0 起，末位第 0 步。', '',
           '、'.join(groups[gid]['ids']),'',f'[逐单元与来源]({k}.json) · [前版](../p4764/{k}.md) · [配对](../../../../tests/gpt5/result/p4765/pairs.csv) · [证据与限制](../../../../tests/gpt5/result/p4765/README.md)',
           '','|匹配条件|对数|平均概率差|原首选 log p 变化 · 甲|乙|','|---|---:|---:|---:|---:|']
    for name,uv in t.pairs.items():
        g=r['pairs'][name]
        if not len(uv):notes.append('|'+labels[name]+'|0|—|—|—|');continue
        notes.append('|%s|%d|%.4f|%s|%s|'%(labels[name],g['n'],g['gap'],fmt(g['first']['ci']['top']),fmt(g['second']['ci']['top'])))
        for a,b in uv:
            seq=t.doc['seq'][a]
            writer.writerow([k,name,a,b,t.rows[a]['text'],t.rows[b]['text'],len(seq)-1,seq[-1],t.base[a],t.token(t.base[a]),t.p[a],t.p[b],
                            t.ref[a],t.ref[b],int(t.hit[a,0]),int(t.hit[b,0]),t.win[a,2],t.win[b,2],t.m['gap'][a],t.m['gap'][b]])
    notes+=['','同首选、末位位置和 ID、概率差不超过 0.05。前 3 行按正确对错误，后两行同词族换角色。无配对留空。效应为关群减原样，单位 nat。重复家族只作描述。','','## 原生功能与反例','']
    if t.q:
        db['exploratoryColor']=cs=signs(t)
        db['crossRole']=x['crossRole']
        notes+=['每格为 Up 正号次数。仅列本题原先答对行，题面给定颜色。由本批结果发现，不能据此命名颜色专属神经元。','',
                '|答案|行数|9998|7339|15287|','|---|---:|---:|---:|---:|']
        for name,stats in cs.items():notes.append('|'+name+'|'+str(stats['n'])+'|'+'|'.join(str(stats[u]['positive']) for u in t.units)+'|')
        notes+=['','### 对已有候选边的核对','','|单元|只减两头投影反号|关双头反号|关邻头反号|关两 MLP 反号|关前移 MLP 反号|','|---|---:|---:|---:|---:|---:|']
        for key in t.units:
            e=cs['ALL'][key];q=r['projection']['sources']['color'][key]['interventions']
            notes.append(f"|{key}|{e['directFlip']}|{e['headFlip']}|{e['ctrlFlip']}|{q['mlps']['upFlip']}|{q['mlpsCtrl']['upFlip']}|")
        notes+=['','两头投影已包含在注意力输出内，不重复计。加性核算固定原分母，真实关断会触发后续重算。正确题联合阻断后补 Up 的首选变化 '+fmt(r['full']['color1']['ci']['upGain'])+'，未通过完整路径。']
        indices=[3498,3499]+list(np.flatnonzero((t.task=='color')&t.hit[:,0]&~t.hit[:,t.ix('both')])[:1])
    elif k=='glm':
        db['rivals']=x['rivals'];indices=[]
        notes+=['|原文分组|条件|原首选增量|原第二增量|分差增量|原第二夺位|其他词夺位|原文升名次|降名次|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for s,u in zip(['hit','miss'],t.pairs['natural'].T):
            for a in ['off','ctrl','early','late']:
                g=x['rivals'][s][a]
                notes.append(f"|{s}|{a}|{g['leaderGain']:+.4f}|{g['secondGain']:+.4f}|{g['gap']:+.4f}|{g['second']}|{g['other']}|{g['rankImproved']}|{g['rankLost']}|")
            indices.extend([u[np.argmin(t.m['gap'][u])],u[np.argmax(t.m['gap'][u])]])
        indices+=[93,276]
        notes+=['','原文未命中不等于语义错误。扩大原首选与原第二的分差也可能压低原文。']
    else:
        db['response']=x
        db['space']=space=read(R/'space/conclusion.json')
        db['evidence']['space']=sha(R/'space/picks.npy')
        notes+=['|问尾|条件|复制命中|近义命中|两边均命中|限定两词均答对|两边首选相同|','|---|---|---:|---:|---:|---:|---:|']
        for j,end in enumerate(['Answer:','The answer is','The word is']):
            for a in ['clean','off','ctrl','early','late']:
                g=x['roles'][str(j)][a]
                notes.append(f"|{end}|{a}|{g['detail']['Copy']['copied']}|{g['detail']['Synonym']['synonym']}|{g['both']}|{g['forceBoth']}|{g['unchanged']}|")
        notes+=['','每个问尾 194 个词，交换选项次序，共 388 对。首词是完整指定候选，不能外推到自由释义。']
        u=np.flatnonzero((t.task=='word')&t.good);indices=[u[np.argmin(t.m['margin'][u])],u[np.argmax(t.m['margin'][u])]]
        if len(t.pairs['wordRole']):indices+=list(t.pairs['wordRole'][0])
        notes+=['','### 独立空格之后的指定词（事后补测）','','只在提示末位干预，跟踪原问尾 Answer: 下独立空格后的实际词片。两问都对按同词同选项顺序计。','','|干预|直接复制命中|独立空格|空格后新增|合计|两问均对|','|---|---:|---:|---:|---:|---:|']
        for a,v in space.items():
            z=v['Copy']
            notes.append(f"|{a}|{z['initial']}|{z['space']}|{z['restored']}|{z['total']}|{v['both']}|")
        notes+=['','[空格续写逐行证据](../../../../tests/gpt5/result/p4765/space/case_results.jsonl)']
        items=[json.loads(z)for z in (R/'space/case_results.jsonl').read_text('utf8').splitlines() if json.loads(z)['arm']=='off']
        assert len(items)==120 and all(z['greedyUntilFirstMiss']==[220,16] for z in items)
        u=np.flatnonzero((t.frame==0)&(t.role=='Copy'))
        v=u[t.hit[u,0]&~t.hit[u,2]]
        assert len(v)==84 and (t.win[v,2]==220).sum()==73
        db['formatBranch']=dict(tokens=[220,16],text=' 1',targetFirst=sum(t.order[z['row']]==0 for z in items).item(),targetSecond=sum(t.order[z['row']]==1 for z in items).item(),tokenLost=84,tokenLostToSpace=73)
        notes+=['','关闭原群后 120 条独立空格后全接数字 1。目标词在备选第一位 53 条、在第二位 67 条。原先正确而关群后不再首选的 84 条中有 73 条进入该分支。未追踪数字后续，不将它解释成选项编号。']
        indices+=[4074,4075]
    notes+=['','## 事后选择的可回查样本','','按极值、路径变化或配平例子展示，不用于定门槛。']
    for i in indices:
        names=['clean','heads','headUp','both','up']if t.q else ['clean','off','ctrl']
        notes+=['',f"行 {i}，{t.rows[i]['text']}。参考片段 {t.token(t.ref[i])!r}。",'，'.join(a+' '+repr(t.token(t.win[i,t.ix(a)]))for a in names)]
    db['examples']=list(map(int,indices))
    write(release/f'{k}.json',db);(release/f'{k}.md').write_text('\n'.join(notes)+'\n','utf8')
    for i in indices:
        card=lookup(k,next(iter(t.units)),int(i));assert any(y['row']==i for y in card['cases'])
    return db
if __name__=='__main__':
    release.mkdir(exist_ok=True)
    with (R/'pairs.csv').open('w',encoding='utf-8-sig',newline='')as o:
        w=csv.writer(o);w.writerow('model comparison rowA rowB promptA promptB position lastID originalID originalToken pA pB refA refB hitA hitB offA offB gapChangeA gapChangeB'.split())
        for k in MODELS:
            db=publish(Atlas(k),w);print(k,db['examples'],db['verdict'])
