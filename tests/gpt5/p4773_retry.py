"""Restore the missing runner import before any cross data were loaded. Preserve failure log."""
import p4773_cross as x
from p4773_panel import *
if __name__=='__main__':
    x.Cross.get=x.orig.Data.get
    x.runner=x.orig.runner
    x.runtime.run(x.cross,'cross')
