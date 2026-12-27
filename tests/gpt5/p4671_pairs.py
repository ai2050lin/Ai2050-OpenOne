"""Qualified family and color contrasts, independently of trial outcome."""
from p4671_pick import *
import p4671_pick as pick

def build():
    pick.data=read(B/"qualification.json")["results"]
    retained=read(B/"chosen.json")
    output=[]
    for domain,unit in [("flower","genus"),("object","genus"),("object","family")]:
        for level in ("stable","strict"):
            for form in ("first","any","both"):
                groups=defaultdict(list)
                for i in retained:
                    r=panel[i]
                    a=grade(models,level,i)
                    if domain!=r["domain"] or not r[unit]:continue
                    if form=="both" and (len(a)!=2 or not all(a)):continue
                    if not any(a) or form=="first" and not a[0]:continue
                    groups[r[unit]].append((i,a.index(True)))
                for key,values in groups.items():
                    counts=Counter()
                    ordered=sorted(values,key=lambda x:panel[x[0]]["id"])
                    for (i,j),(h,l) in itertools.combinations(ordered,2):
                        same=panel[i]["gold"]==panel[h]["gold"]
                        counts[same]+=1
                        output.append(dict(domain=domain,unit=unit,group=key,level=level,form=form,
                                           same=same,first=counts[same]==1,i=i,j=j,h=h,l=l))
    write(B/"pairs.json",output)
    print(Counter((r["domain"],r["unit"],r["level"],r["form"])for r in output if not r["same"]and r["first"]))

if __name__=="__main__":build()
