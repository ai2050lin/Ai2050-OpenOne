"""Extract a basic colour only from a completed, affirmative whole-object answer."""
import re
import unicodedata

BASIC=('black','blue','brown','gray','green','orange','pink','purple','red','white','yellow')
TOKENS=r'\b(?:'+'|'.join((*BASIC,'grey'))+r')\b'
WRAPS=(('**','**'),('__','__'),('*','*'),('_','_'),(chr(96),chr(96)),('"','"'),("'","'"),('“','”'),('‘','’'))
HEDGES=r"\b(?:maybe|might|perhaps|possibly|sometimes|either|unless|depending|depends|if|may|could|rather than|instead of)\b"
PARTS=r"\b(?:peel|rind|skin|shell|outer|inner|inside|outside|flesh|pulp|exterior|interior|rim|keys|tips|underside|leaves|stems?)\b"
NEGATION=r"\b(?:not|never|except|without|neither|nor)\b|n['’]t\b"

def canonical(word):
    return 'gray' if word=='grey' else word

def peel(text):
    value=text.strip();removed=False
    for _ in range(4):
        pair=next(((left,right) for left,right in WRAPS if len(value)>len(left)+len(right) and value.startswith(left) and value.endswith(right)),None)
        if not pair:break
        left,right=pair
        value=value[len(left):-len(right)].strip()
        removed=True
    return value,removed

def style(text):
    lowered=unicodedata.normalize('NFKC',text).strip().lower()
    punct=lowered[-1:] in {'.','!'}
    s=lowered[:-1].rstrip() if punct else lowered
    core,wrapped=peel(s)
    if wrapped and not punct and core[-1:] in {'.','!'}:
        punct=True
        core=core[:-1].rstrip()
    if core in (*BASIC,'grey'):
        label=('markup' if wrapped else 'punctuation' if punct else 'bare')
        return label,canonical(core)
    return 'other',None

def interpret(raw,ended,noun,attribute):
    value=unicodedata.normalize('NFKC',raw).strip().lower()
    form,single=style(value)
    colors=sorted({canonical(c) for c in re.findall(TOKENS,value)})
    response=dict(eos=bool(ended),form=form,single_colour=bool(ended and single),value=None,reason=None)
    if not ended:
        response['reason']='truncated'
    elif attribute=='shape':
        response['reason']='noncolour_response' if re.search('[a-z]',value) and not colors else 'empty_or_colour'
    elif single:
        response.update(reason='affirmative',value=single)
    elif re.search(NEGATION,value):
        response['reason']='negated_or_contrasted'
    elif len(colors)>1:
        response['reason']='multiple_colours'
    elif re.search(HEDGES,value):
        response['reason']='uncertain_or_conditional'
    elif re.search(PARTS,value):
        response['reason']='qualified_part'
    elif not colors:
        response['reason']='no_basic_colour'
    else:
        name=re.escape(noun.lower())
        obj=rf'(?:(?:a|an|the|an ordinary|a typical|an average) )?{name}'
        shade=r'(?:(?:typical|usual|common|natural|normal|characteristic|most common) )?(?:colou?r|hue)'
        context=r'(?:(?:,? (?:in (?:ordinary |natural )?daylight|in everyday life|under normal conditions)|, as it (?:appears|would appear) in daylight,?))?'
        adverb=r'(?:(?:typically|usually|generally|commonly|predominantly|mostly) )?'
        subject=rf'(?:it|{obj}|its {shade}|the {shade} of {obj})'
        predicate=rf"(?:{subject}{context} (?:is|looks|appears) |it[’']s ){adverb}"
        intro=rf'(?:{predicate}|(?:{shade}|answer):\s*)'
        match=re.fullmatch(intro+r'(.+)',value)
        word=style(match[1])[1] if match else None
        if word and [word]==colors:
            response.update(reason='affirmative',value=word,form='sentence')
        else:
            response['reason']='unresolved_statement'
    return response
