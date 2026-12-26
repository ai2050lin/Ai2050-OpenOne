"""Render with the legend outside dense marks. Original chart script stays versioned."""
from p4651_plot import *
fig.subplots_adjust(top=.785,hspace=.55)
axs[0,0].legend(frameon=False,loc='upper center',bbox_to_anchor=(.54,1.0),fontsize=10)
axs[0,0].set_ylim(top=80)
fig.savefig(L/'results.png',dpi=125)
