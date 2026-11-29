"""Frozen first substantive answer-clause coding, including leading punctuation and censoring."""
import re
from b39_continuation_score import score as old_score
from unaided_colour_answer_parser import TOKENS,NEGATION,HEDGES,canonical,interpret

LEAD=re.compile(r"^[\s:;,.!?…_*~\"'“”‘’\-–—]*")
PREFIX=re.compile(r"^(?:answer|the answer is|the colou?r is|its (?:usual |typical )?colou?r is|it is|it's)\s*[:=]?\s*",re.I)
NONBASIC=re.compile(r'\b(?:silver|gold|golden|beige|tan|teal|turquoise|maroon|cyan|navy|ivory|cream|violet|magenta|crimson|lavender|olive|aqua)\b',re.I)
FIX=re.compile(r'^(?:\s|[.!?,;:\-])*(?:actually|correction|i mean|rather|sorry|instead|more accurately)\b',re.I)
def classify(text,ended,noun):
    # Raw offsets refer to original decoded text, no normalisation edits before offsets.
    start=LEAD.match(text).end();tail=text[start:]
    prefix=PREFIX.match(tail)
    if prefix:
        start+=prefix.end();tail=text[start:]
    separator=re.search(r'[.!?\n;]',tail);closed=bool(separator or ended)
    clause=tail[:separator.start()] if separator else tail
    rest=tail[separator.end():] if separator else ''
    matches=list(re.finditer(TOKENS,clause,re.I))
    words={canonical(m.group().lower()) for m in matches}
    full_mentions=[canonical(m.group().lower()) for m in re.finditer(TOKENS,text,re.I)]
    chosen=None;offset=None
    if not closed:state='truncated_open_clause'
    elif not clause.strip():state='no_answer' if ended else 'truncated_no_answer'
    elif separator and separator.group()=='?':state='question'
    elif re.search(NEGATION+'|'+HEDGES,clause.lower()):state='negated_or_qualified'
    elif len(words)>1 or (words and NONBASIC.search(clause)):state='multiple_colours'
    elif FIX.match(rest):state='self_correction'
    elif NONBASIC.search(clause):state='nonbasic_colour'
    elif not words:state='no_basic_first_clause'
    else:
        stripped=clause.strip().strip('*_"“”‘’')
        direct=re.fullmatch(r'(?:(?:a|an|usually|typically|generally|mostly|predominantly|dark|light|bright|deep|pale)\s+){0,3}('+TOKENS+r')(?:\s+(?:in colou?r|in appearance))?',stripped,re.I)
        existing=old_score(clause,True,noun)
        if direct or existing['colour']:
            chosen=next(iter(words));offset=start+matches[0].start();state='affirmative'
        else:state='unresolved_statement'
    return dict(state=state,colour=chosen,offset=offset,clause=clause,closed=closed,mentions=full_mentions,
                eos_only=interpret(text,ended,noun,'color')['value'])
def check_parser():
    examples=[(' \n red.',False,'red'),(' ?\n\n Answer: blue.',False,'blue'),(' gray',True,'gray'),
              (' red or blue.',True,None),(' blue? ',True,None),('silver.',True,None),('red. Actually, blue.',True,None),
              (' red',False,None),('  ',False,None),('Question: What is green?',True,None),(' It is white.',True,'white'),
              (' red. Next question: blue?',False,'red'),('blue, green, and white.',True,None),('grey!',True,'gray')]
    for text,ended,want in examples:assert classify(text,ended,'object')['colour']==want,(text,classify(text,ended,'object'))
    return len(examples)
