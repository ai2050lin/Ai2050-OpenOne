"""Conservative clause-level colour coding with independent exact-EOS endpoint."""
import re
import unicodedata
from unaided_colour_answer_parser import TOKENS, HEDGES, NEGATION, interpret, canonical

def score(text,ended,noun):
    val=unicodedata.normalize('NFKC',text).lower()
    matches=list(re.finditer(TOKENS,val))
    mentions=[dict(word=canonical(m.group()),offset=m.start()) for m in matches]
    strict=interpret(text,ended,noun,'color')
    # Both frozen stems ask for a completion. Leading colon/whitespace/quotes can delay its value.
    lead=re.match(r"^[\s:\"'“‘*_\x60\-–—]*",val).end()
    trimmed=val[lead:]
    # Restrict primary endpoint to one closed first sentence/line (or EOS).
    stop=re.search(r'[.!?\n]',trimmed)
    closed=bool(stop or ended)
    clause=trimmed[:stop.start()] if stop else trimmed
    words=list(re.finditer(TOKENS,clause))
    unique={canonical(m.group()) for m in words}
    state='no_colour' if not words else 'unresolved_statement'
    chosen=None
    if not closed:
        state='length_censored'
    elif len(unique)>1:
        state='multiple_colours'
    elif re.search(NEGATION+'|'+HEDGES,clause):
        state='qualified_or_negated'
    elif len(unique)==1:
        word=words[0]
        candidate=canonical(word.group())
        baseline=interpret(clause,True,noun,'color')
        leading=clause[:word.start()].strip()
        trailing=clause[word.end():].strip(' ”’"\'*_\x60')
        direct=leading in ('','a','usually','typically','generally','mostly','predominantly','dark','light','bright','deep','pale')
        safe_tail=not trailing or bool(re.fullmatch(r'(?:in (?:colou?r|appearance)|(?:in|under) (?:ordinary |natural )?daylight)',trailing))
        if baseline['value'] or (direct and safe_tail):
            chosen=candidate;state='affirmative'
    return dict(colour=chosen,state=state,clause=clause,closed=closed,mentions=mentions,
                offset=(lead+words[0].start()) if chosen else None,strict_full=strict)
