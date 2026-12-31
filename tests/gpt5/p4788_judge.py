"""Frozen short continuation vocabulary. Uses only text after the prompt, never a donor or treatment label."""
from p4788_panel import *
from p4787_judge import hits as prior
import re
broad={'bird':'animal creature vertebrate','mammal':'animal creature vertebrate','insect':'animal creature invertebrate arthropod',
       'flower':'plant flora vegetation','fruit':'food produce plant','vegetable':'food produce plant','instrument':'object device equipment',
       'vehicle':'machine object device','tool':'object device equipment machine','furniture':'object item furnishing_item'}
def matches(text,a):
    x=prior(text,a)
    if a==0:
        for w in 'purple blue pink violet beige maroon magenta lavender turquoise'.split():
            if re.search(r'\b'+w+r'\b',text.lower()):x.append(w)
    return list(dict.fromkeys(x))
def judge(r,d):
    a=r['task'];v=r['value'];s=d['text'].lower()
    hits=matches(s,a)
    if d['stop']=='limit':return 'limit'
    if re.search(r'\b(?:not|never|no|isn|cannot|except)\b',s):return 'neg'
    if len(hits)>1:return 'multi'
    if hits:return 'keep' if hits[0]==v else 'switch'
    if v in broad and any(re.search(r'\b'+w+r's?\b',s)for w in broad[v].split()):return 'broad'
    return 'unknown'
def locate(r,d,tk):
    if judge(r,d)!='keep':return None
    text=d['text'];a=r['task'];val=r['value']
    words=list(re.finditer(r'[a-z]+',text.lower()))
    end=next(w.end()for w in words if val in matches(text[:w.end()],a))
    start=max(w.start()for w in words if w.start()<end and val in matches(text[w.start():end],a))
    return next(j for j in range(len(d['tokens'])) if len(tk.decode(d['tokens'][:j+1],skip_special_tokens=True))>start)
