"""Exploratory residual and response-direction diagnostics on held-out questions."""
from p4674_metrics import *


def analysis(tag):
    d={key:v[:,2:] for key,v in loaded(tag).items()}
    z=d["natural"]
    goal=z[:,alt]-z
    out={}
    for mode in ["free","hold"]:
        obj={}
        same=d["same_"+mode]
        switch=d["switch_"+mode]
        both=d["both_"+mode]
        delta=d["delta_"+mode]
        natural_other=goal[idx^2]
        def paired(x):
            return x-x[idx^2]
        for key,r in [("switch",switch-z),("delta",delta-z),("whole",both-z),
                      ("cross",both-same),("other",natural_other)]:
            obj[key]=dict(
                receiver=interval(remove_common(r)*remove_common(goal),remove_common(goal)**2),
                donor=interval(remove_common(r)*remove_common(natural_other),remove_common(natural_other)**2),
                paired=recovery(paired(r),paired(goal)),
                donorMinusRecipient=interval((r-natural_other)**2-(r-goal)**2))
        obj["nonadd"]=interval((both-same-switch+z)**2,goal**2)
        obj["gain"]=interval((both-z[:,alt])**2-(delta-z[:,alt])**2)
        obj["gain_R"]=interval((both-z[:,alt])**2-(delta-z[:,alt])**2,goal**2)
        obj["q"]=interval((d["delta_hold"]-z[:,alt])**2-(d["delta_free"]-z[:,alt])**2)
        out[mode]=obj
    # Only the bidirectional successes within one name and question frame.
    eligible=(y!=y[:,alt])&(z.argmax(2)==y)&(z[:,alt].argmax(2)==y[:,alt])
    for k in ["switch_free","delta_free","both_free","far_delta_free","alias_delta_free"]:
        hit=(d[k].argmax(2)==y[:,alt])
        out[k]=dict(eligible_both=int(eligible[:,::2].sum()),both=int((hit&hit[:,alt]&eligible)[:,::2].sum()))
    write(B/(tag+"_extra.json"),out)


if __name__=="__main__":
    for tag in models:
        analysis(tag)
