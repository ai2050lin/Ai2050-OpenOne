"""Frozen conservative decoder. All rules receive only a question's task and generated answer."""
from p4787_panel import *
import re
labels={v:[x.replace('_',' ')for x in rest]for line in syn.splitlines()for v,*rest in [line.split()]}
def hits(text,task):
    text=' '+re.sub('[^a-z]+',' ',text.lower()).strip()+' '
    values=[]
    for line in bank.split('\n#\n')[task].splitlines():
        v=line.split()[0]
        for x in labels[v]:
            pat=r'\b'+re.escape(x)+r'\b'
            if task==2 and ' 'not in x:
                stem=x[:-1] if x.endswith('e') and not x.endswith('ee') else x
                pat=r'\b(?:'+re.escape(x)+r'(?:s|es|d|ed)?|'+re.escape(stem)+r'(?:ing|ed|ting|ging|ning|ping))\b'
            m=re.search(pat,text)
            if m:values.append((m.start(),v))
    return list(dict.fromkeys(v for _,v in sorted(values)))
def judge(r,a):
    x=a['text'];v=hits(x,r['task'])
    if a['stop']=='limit':return 'truncated'
    if re.search(r'\b(?:not|never|neither|no|isn|cannot|except)\b',x.lower()):return 'ambiguous'
    if not v:return 'unknown'
    if len(v)>1:return 'multi'
    return 'target' if v[0]==r['value'] else 'alternate'
