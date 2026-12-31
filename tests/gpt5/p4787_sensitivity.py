"""Post hoc stress tests. Do not retroactively promote or change frozen endpoints."""
from p4787_stats import *
def sensitivity(tag):
    g=table(output(tag))
    more=re.compile(r'\b(?:purple|violet|pink|blue|beige|lavender|maroon|magenta|cyan|turquoise|lilac|mauve|indigo)\b',re.I)
    def color(i,k):
        return rows[i]['task']==0 and bool(more.search(g[i][k]['text']))
    def score(allids):
        ix=[i for i in allids if ok(g,i)]
        flagged=[i for i in ix if any(color(i,k)for k in ['natural','first'])]
        valid=[i for i in ix if i not in flagged]
        def numbers(ii):
            def one(k):
                u=[i for i in ii if g[i][k]['label']not in ('target','alternate')or color(i,k)]
                return dict(unresolved=u,other=[i for i in ii if g[i][k]['label']=='alternate'and not color(i,k)])
            return dict(n=len(ii),off=one('off'),equal=one('equal'))
        scorable=[i for i in valid if all(g[i][k]['label']in ('target','alternate')and not color(i,k) for k in ('off','equal'))]
        return dict(flags=flagged,exclude= numbers(valid),resolved=numbers(scorable))
    res=dict(all=score(test),primary=score(primary))
    # Export every changed natural/off/control response, including losses in specificity.
    clip=lambda s:s.strip().replace('\n',' ↵ ').replace('|','／')
    lines=['### '+tag+' · 双问合格后撤群或等幅干预改变文字的全部样本','',
           '按去首尾空白后的文本列出。截断项只显示已有片段。正文用冻结词表判定，额外色词列按事后扩充名单排查。','',
           '| 行号 · 物体 | 自然 | 撤群 | 等幅 | 换问回填 | 同值异物 | 异值异物 |',
           '|---|---|---|---|---|---|---|']
    for i in test:
        if not ok(g,i):continue
        k0=clip(g[i]['natural']['text'])
        if all(clip(g[i][k]['text'])==k0 for k in ('off','equal')):continue
        def cell(k):
            x=g[i][k];extra='〔其他色词〕'if color(i,k)else''
            suffix='〔截断〕'if x['stop']=='limit'else '〔'+x['label']+'〕'if x['label']!='target'else''
            return clip(x['text'])+suffix+extra
        lines.append('| '+str(i)+' · '+rows[i]['name']+' | '+' | '.join(cell(k)for k in ['natural','off','equal','rephrase','same','other'])+' |')
    (R/tag/'examples.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(R/tag/'sensitivity.json',res)
    print(tag,res['all'],res['primary']['resolved']['n'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:sensitivity(tag)
