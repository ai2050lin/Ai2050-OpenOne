"""Human-readable contrasts. Trigger fit and complete meaning are separate denominators."""
from p4788_stats import *
def clip(s):return s.strip().replace('|','／').replace('\n',' ↵ ')
def med(d):
    return clip(d['text'])+'〔'+d['label']+'〕'
def review(tag):
    p=R/tag;d=data(tag);stats=read(p/'stats.json')
    a=table(d);q=table(d,'qa')
    out={};tab=['### '+tag+' · 四格完整生成复查','',
      '每行只显示模型在提示后的实际续写。首词的前导空格及尾部换行略去。keep 是唯一命中标签，switch 是唯一命中异值，broad 是词表识别的宽泛描述，multi 与 limit 表示多值与达到上限。unknown 或 neg 不判错。行号对应 panel.json。','']
    for style,g,arms1 in [('stem',a,arms),('qa',q,qaArms)]:
        exact=stats['all']['matched']if style=='stem'else stats['qa']['exact']
        aligned=[i for i in g if g[i]['natural']['exact']]
        dual=[i for i in g if g[i]['natural']['label']=='keep' and g[i]['donor']['label']=='keep']
        triggered=[i for i in g if g[i]['natural']['trigger']!=None]
        sub=dict(expected=len(exact),nat=len(g),fired=len(triggered),onset=len(aligned),retainedDouble=len(dual),
            amongTriggered=count(g[i]['natural']['label']for i in triggered),
            donorLead=count(g[i]['donor']['lead']for i in g),lead=count(g[i]['natural']['lead']for i in g),
            byArm={})
        for k in arms1:
            def readids(ix):
                shifted=[i for i in ix if g[i][k]['text'].strip()!=g[i]['natural']['text'].strip()]
                first=[i for i in ix if g[i][k]['tokens'][0]!=g[i]['natural']['tokens'][0]]
                at=[]
                for i in ix:
                    x,y=g[i]['natural'],g[i][k];t0=x['trigger']
                    if t0!=None and y['trigger']==t0 and x['tokens'][:t0]==y['tokens'][:t0]:at.append(i)
                lexical=[i for i in at if g[i][k]['tokens'][g[i][k]['trigger']]!=g[i]['natural']['tokens'][g[i][k]['trigger']]]
                return dict(n=len(ix),textChanges=len(shifted),changesKept=sum(g[i][k]['label']=='keep'for i in shifted),openingChanges=len(first),comparable=len(at),
                     termChanges=len(lexical),termChangedOutcome=count(g[i][k]['label']for i in lexical),labels=count(g[i][k]['label']for i in ix))
            sub['byArm'][k]=dict(exact=readids(exact),alignedOne=readids(aligned),double=readids(dual),reached=readids(triggered))
        out[style]=sub
        names=['natural','open','content','both','energy']+(['lateEnergy','old']if style=='stem'else [])+['self']+(['same','second'] if style=='stem'else [])+['other']
        tab+=['### '+style+' · 合格行中四格或等幅改变文字的样本','',
            '| 行 · 物名 | '+' | '.join(names)+' |','|---|'+'---|'*len(names)]
        for i in exact:
            if all(clip(g[i]['natural']['text'])==clip(g[i][k]['text'])for k in names[1:]if k not in ('self','same','second','other','old')):continue
            tab+=['| '+str(i)+' · '+rows[i]['name']+' | '+' | '.join(med(g[i][k])for k in names)+' |']
        print(tag,style,'nat/fire/onset/exact',len(g),len(triggered),len(aligned),len(exact))
        print([(k,v['exact']['textChanges'],v['exact']['termChanges'],v['exact']['termChangedOutcome'])for k,v in sub['byArm'].items() if k in ('open','content','both','energy','lateEnergy')])
        for i in exact:
            if not any(g[i][k]['label']in ('broad','switch')for k in names[:5]):continue
            print(i,rows[i]['name'],' | '.join(med(g[i][k]) for k in names))
    write(p/'review.json',out)
    (p/'examples.md').write_text('\n'.join(tab)+'\n',encoding='utf8')
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:review(tag)
