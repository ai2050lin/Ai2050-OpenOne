"""Add a separate, exploratory within-frame cross-family summary to the board."""
from p4576_analyze import *
a=R/'atlas/board.json'
check_write(R,5*2**20)
b76=jsonread(a)
b76['withinFrame']=jsonread(A76/'transfer.json')['result']
save(a,b76)
print(sha(a))
