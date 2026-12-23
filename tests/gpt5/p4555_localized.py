"""Causal effect sizes in selected and energy-matched heads and four time windows."""
from p4555_effects import *
def main(stage):
    if stage=='headtest':
        modes={'heads':[['selected',1,2,3],['control',4,5,6]]};scripts=['engine','localized']
    else:
        require(stage=='timing','stage')
        modes={'windows':[['early',1,2,3],['middle',4,5,6],['later',9,10,11],['last',12,13,14]]};scripts=['engine','localized','windows']
    calc(protocols(stage,modes,scripts),lambda d,s:response(d,s,modes))
if __name__=='__main__':main(sys.argv[-2])
