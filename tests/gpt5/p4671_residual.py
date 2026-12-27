"""Exploratory checks after seeing Qwen: remove the target color, guard donor reuse."""
from p4671_metrics import *
def run_residual(tag):
    path=done(tag[0])
    donors=read(B/(tag+"_donors.json"))
    rows=read(B/(tag+"_trial.json"))
    x=np.load(path/"effects.npz")
    target,a,b=np.array(donors["arms"]).T
    flag={(m["i"],m["j"]):m for m in donors["matched"]}
    meta=[flag[rows[k]["i"],rows[k]["j"]]for k in target]
    idx=np.array([m["i"]for m in meta])
    gold=np.array([panel[i]["gold"] for i in idx])
    original=x["natural"][target]
    omit=np.arange(11)[None]!=gold[:,None]
    def reduced(y):
        return centered(y[omit].reshape(-1,10))
    ans={}
    details=[]
    for dep in ("8","20"):
        variants=x["donor"+dep]
        errors=np.stack([norm(reduced(v-original))for v in variants])
        error=norm(centered(variants-original))
        scaled=np.stack([1-(unit(reduced(v))*unit(reduced(original))).sum(1) for v in variants])
        family=np.array([panel[i]["family"]for i in idx])
        for form in [0,1]:
            keep=np.array([r["both"]and r["within"]and panel[r["i"]]["domain"]=="object" and rows[k]["kind"]==form
                           for r,k in zip(meta,target)])
            unique=np.zeros(len(target),bool)
            used=set()
            for j in np.flatnonzero(keep):
                other=meta[j]["other"]
                if other in used or idx[j] in used:continue
                used.update([other,idx[j]])
                unique[j]=True
            match=(x["natural"][a].argmax(1)==gold)&(x["natural"][b].argmax(1)==gold)&(original.argmax(1)==gold)
            for subset,ok in [("all",keep),("unique",unique),("allcorrect",keep&match)]:
                stat={}
                for name,err in [("full",error),("rest",errors),("angle",scaled)]:
                    delta=err[1]-err[0]
                    stat[name]=dict(gap=grouped(delta[ok],family[ok]),wins=int((delta[ok]>0).sum()),
                                    n=int(ok.sum()),avg=err[:,ok].mean(1).tolist())
                ans[f"{dep}_{form}_{subset}"]=stat
            if dep=="8" and form==1:
                for j in np.flatnonzero(keep):
                    details.append([int(target[j]),int(a[j]),int(b[j]),rows[target[j]]["text"].splitlines()[1],
                                    rows[a[j]]["text"].splitlines()[1],rows[b[j]]["text"].splitlines()[1],
                                    int(unique[j]),int(match[j]),*error[:,j].tolist(),*errors[:,j].tolist(),
                                    *[colors[k]for k in variants[:,j].argmax(1)]])
    write(B/f"{tag}_residual.json",ans)
    with (B/f"{tag}_matched.csv").open("w",encoding="utf-8-sig",newline="")as f:
        out=csv.writer(f)
        out.writerow("target own other name alias control unique allcorrect fullA fullB fullAB fullBA restA restB restAB restBA ansA ansB ansAB ansBA".split())
        out.writerows(details)
    for k in ["8_1_all","8_1_unique","8_1_allcorrect"]:
        print(tag,k,[(name,r["n"],r["wins"],np.round(r["gap"],3).tolist()) for name,r in ans[k].items()])
if __name__=="__main__":
    for tag in sys.argv[1:]:run_residual(tag)
