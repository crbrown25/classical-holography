"""Recreate the two panels of Fig. 1 from the synthetic wall measurements."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from fixed_wall import simulate_response, invert_trace
from scipy.interpolate import CubicSpline
import numpy as np


def main():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8.6, 'mathtext.fontset': 'dejavusans',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#52616a', 'axes.linewidth': .65, 'xtick.major.width': .65,
        'ytick.major.width': .65, 'axes.labelcolor': '#162c39', 'text.color': '#162c39',
        'xtick.color': '#314451', 'ytick.color': '#314451', 'pdf.fonttype': 42
    })
    fig, (trace, mass) = plt.subplots(1, 2, figsize=(6.42, 2.53))
    fig.subplots_adjust(left=.10, bottom=.19, right=.979, top=.745, wspace=.35)
    for ax in (trace, mass):
        ax.grid(axis='y', color='#dbe3e5', lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(direction='out', length=3, pad=3)
    trace.set_title(r'(a)  Wall response $R^2 D(t)$', loc='left', fontsize=9.2, pad=6)
    mass.set_title(r'(b)  Recovered $m(r)/m(R)$', loc='left', fontsize=9.2, pad=6)
    trace.set(xlabel=r'Elapsed time $t/R$', xlim=(0,2.22), xticks=[0,.5,1,1.5,2.2],
              ylim=(-1.28,-.405), yticks=[-1.2,-1,-.8,-.6])
    mass.set(xlabel=r'Areal radius $r/R$', xlim=(.297,1.007), xticks=[.3,.5,.7,.9,1.],
             ylim=(0,1.025), yticks=[0,.25,.5,.75,1.])
    mass.yaxis.set_major_formatter(PercentFormatter(1,0))
    mass.axvline(.5, color='#84949b', lw=.85, linestyle=':', zorder=1)
    z=np.linspace(0,1.1,1001)
    for j, (label, color, style) in enumerate([
            (r'Density proportional to $1/r$', '#006968', '-'),
            ('Uniform density', '#ac4619', (0,(4.4,2.2)))], 1):
        signal=simulate_response(z[-1],len(z)-1,j)
        r, _, m, _=invert_trace(z,signal)
        fraction=m/m[0]
        trace.plot(2*z,signal,label=label,color=color,ls=style,lw=1.65)
        mass.plot(r,fraction,color=color,ls=style,lw=1.65)
        value=CubicSpline(r[::-1],fraction[::-1])(.5)
        mass.plot(.5,value,'o' if j==1 else 's',ms=4,color=color,zorder=4)
        mass.annotate(f'{value:.1%}'.replace('.0%', '%'), (.5,value),
                      xytext=((-29,9) if j==1 else (10,-7)), textcoords='offset points',
                      ha='center' if j==1 else 'left', va='center', color=color,
                      arrowprops={'arrowstyle':'-', 'color':color, 'lw':.75},
                      fontsize=8.6, weight='bold')
    fig.legend(loc='upper center', ncol=2, frameon=False, columnspacing=2.6, handlelength=3,
               bbox_to_anchor=(.53,1.015), fontsize=9)
    fig.savefig(Path(__file__).resolve().parent.parent/'Reconstruction.pdf',
                metadata={'CreationDate':None, 'Title':'Dipole response and reconstructed mass fractions'})
    plt.close(fig)


if __name__ == '__main__':
    main()
