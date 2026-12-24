"""Figures drawn only from confirmed numbers (facts.py). python -B figures.py [2 3 4]"""
import sys, os; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from facts import load
F = load(); g = lambda k: F[k][0]; HERE = os.path.dirname(os.path.abspath(__file__)); INK, SOFT, GRID = '#191919', '#666666', '#e3e3e3'; QU, CL, NE = '#257de0', '#f47230', '#00b894'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8.5, 'axes.edgecolor': '#9c9c9c', 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': SOFT, 'ytick.color': SOFT, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7, 'pdf.fonttype': 42, 'axes.titlesize': 9, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
def save(f, n): f.savefig(f'{HERE}/figures/fig{n}.png', dpi=300); f.savefig(f'{HERE}/figures/fig{n}.pdf'); plt.close(f); print('figure', n)
def fig2():
    K = [('noent', 'No entanglement'), ('rbf', 'Gaussian kernel'), ('logit', 'Logistic regression'), ('trees', 'Boosted trees'), ('level', 'Rule: level now'), ('trend', 'Rule: level and\nrecent rise')]
    f, A = plt.subplots(1, 4, figsize=(7.2, 2.7), sharey=True, sharex=True, layout='constrained')
    for a, s in zip(A, (50, 100, 250, 1000)):
        a.axvline(0, color='#9c9c9c', lw=.9); a.set_title(f'{s:,} labeled cases' + (' (main)' if s == 100 else ''), fontsize=8.5)
        for i, (k, _) in enumerate(K): p = f'e1.{s}.{k}'; a.plot([g(p + '.lo'), g(p + '.hi')], [i, i], color=QU, lw=2, solid_capstyle='round'); a.plot(g(p + '.d'), i, 'o', color=QU, ms=6, mec='white', mew=1)
        a.set_yticks(range(len(K)), [n for _, n in K]); a.grid(axis='x', color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=0); a.spines['left'].set_visible(False); a.set_xticks([-.08, 0, .08], ['−0.08', '0', '+0.08'])
    A[0].invert_yaxis(); A[0].tick_params(axis='y', colors=INK); f.supxlabel('Quantum kernel minus control, average precision (right of zero: quantum better)', fontsize=8.5); save(f, 2)
def fig3():
    sets = [('e2', 'River set A', '-', 1)] + ([('e6', 'River set B', (0, (3, 2)), .55)] if 'e6.q2' in F else [])
    X = {'q': {'Memory states': (2, 3, 4), 'Free parameters': (21, 51, 93), 'Stored numbers when simulated': (3, 8, 15)}, 'c': {'Memory states': (2, 3, 4, 5), 'Free parameters': (13, 29, 51, 79), 'Stored numbers when simulated': (1, 2, 3, 4, 8, 15)}}
    assert X['q']['Free parameters'] == tuple(g(f'c.useq{d}') for d in (2, 3, 4)) and X['c']['Free parameters'] == tuple(g(f'c.usec{d}') for d in (2, 3, 4, 5)) and X['q']['Stored numbers when simulated'] == tuple(g(f'e5.store.q{d}') for d in (2, 3, 4)) and X['c']['Stored numbers when simulated'] == tuple(g(f'e5.store.c{d}') for d in (2, 3, 4, 5, 9, 16))
    f, A = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True, layout='constrained')
    for a, (name, v) in zip(A, (('Memory states', 'Quantum ahead'), ('Free parameters', 'Quantum behind or level'), ('Stored numbers when simulated', 'Quantum behind'))):
        for e, lab, ls, al in sets:
            val = lambda k: g(f'{e}.{k}') if f'{e}.{k}' in F else g(f'e5.{k}')
            for t, col, ds, mk in (('c', CL, (2, 3, 4, 5, 9, 16), 's'), ('q', QU, (2, 3, 4), 'o')):
                x = X[t][name]; a.plot(x, [val(f'{t}{d}') for d in ds[:len(x)]], ls=ls, color=col, lw=2, alpha=al, marker=mk, ms=6, mec='white', mew=1, label=('Quantum' if t == 'q' else 'Classical') + (f', {lab.lower().replace("set a", "set A").replace("set b", "set B")}' if len(sets) > 1 else ''))
        a.set_xlabel(name); a.set_title(v, fontsize=8.5); a.grid(axis='y', color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=0)
    A[0].set_xticks([2, 3, 4, 5]); A[2].set_xscale('log'); A[2].set_xticks([1, 2, 4, 8, 16], ['1', '2', '4', '8', '16']); A[2].minorticks_off(); A[0].set_ylabel('Bits per 3-hour step (lower is better)'); h, l = A[0].get_legend_handles_labels(); f.legend(h, l, loc='outside lower center', ncols=4, frameon=False, fontsize=8, handlelength=2.6); save(f, 3)
def fig4():
    f, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3), layout='constrained'); C = {2: '#84b9f3', 3: '#257de0', 4: '#0e3d7e'}; E = [('e0003', .0003), ('e001', .001), ('e003', .003), ('e01', .01), ('e03', .03)]
    def draw(ax, xs, ks, col, mk, lab, off):
        x = [v * off for v in xs]; ax.plot(x, [g(k + '.d') for k in ks], color=col, lw=1.4, zorder=2); ax.vlines(x, [g(k + '.lo') for k in ks], [g(k + '.hi') for k in ks], color=col, lw=1.6, zorder=3); ax.plot(x, [g(k + '.d') for k in ks], ls='none', color=col, marker=mk, ms=6, mec='white', mew=.9, label=lab, zorder=4)
    for q, mk, o in ((2, 'o', .9), (3, 's', 1), (4, '^', 1.11)): draw(a, [v for _, v in E], [f'e5.N{q}.{k}' for k, _ in E], C[q], mk, f'{q} memory states', o)
    for s, lab, col, mk, o in (('none', 'No hardware error', QU, 'o', .76), ('ion', 'Ion trap', NE, 's', 1), ('good', 'Superconducting, better end', '#6a4ce2', '^', 1.32)): draw(b, [10**e for e in range(2, 8)], [f'e5.R2.{s}.{e}' for e in range(2, 8)], col, mk, lab, o)
    for ax, t, x in ((a, 'Hardware errors, unlimited runs', 'Error rate per two-qubit gate, reading and waiting period'), (b, 'Limited runs, two memory states', 'Circuit runs per forecast')): ax.axhline(0, color='#9c9c9c', lw=.9, zorder=1); ax.set_xscale('log'); ax.set_title(t, fontsize=8.5); ax.set_xlabel(x); ax.grid(axis='y', color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0, which='both'); ax.legend(frameon=False, fontsize=8, loc='upper left' if ax is a else 'upper right')
    a.set_xticks([v for _, v in E], ['0.0003', '0.001', '0.003', '0.01', '0.03']); a.minorticks_off(); b.set_xticks([10**e for e in range(2, 8)], ['100', '1,000', '10,000', '100,000', '1 million', '10 million'], fontsize=7.2); b.minorticks_off(); a.set_ylabel('Quantum minus classical, bits per step\n(below zero: quantum better)'); save(f, 4)
def fig1():
    from matplotlib.patches import FancyBboxPatch, Circle
    f, A = plt.subplots(3, 1, figsize=(7.2, 5.6), layout='constrained', gridspec_kw={'height_ratios': [1, 1.05, .95]}); LB, LO = '#dcebfb', '#fde3d6'
    def box(a, x, y, w, h, s, fc=LB, ec=QU, fs=8): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fc, ec=ec, lw=1, zorder=3)); a.text(x + w / 2, y + h / 2, s, ha='center', va='center', fontsize=fs, zorder=4)
    def meter(a, x, y): box(a, x, y - .24, .55, .48, '', 'white', INK); a.plot([x + .12, x + .2, x + .275, x + .35, x + .43], [y - .1, y + .04, y + .08, y + .04, y - .1], color=INK, lw=.9, zorder=5); a.plot([x + .275, x + .4], [y - .1, y + .13], color=INK, lw=.9, zorder=5)
    for a, t in zip(A, ('a  Quantum kernel (Experiment 1)', 'b  Trained circuit (Experiment 4)', 'c  One step of the quantum memory (Experiments 2, 3, 5 and 6)')): a.set_xlim(0, 14); a.axis('off'); a.set_title(t, fontsize=9)
    a = A[0]; a.set_ylim(-.3, 3.3)
    for k in range(6): a.plot([1.2, 12.2], [.25 + .5 * k] * 2, color='#9c9c9c', lw=.8, zorder=1); a.text(1.05, .25 + .5 * k, f'$x_{6 - k}$', ha='right', va='center', fontsize=8)
    for x in (1.7, 5.7): box(a, x, 0, .8, 3, 'H on\neach\nqubit', 'white', INK)
    for x in (3, 7): box(a, x, 1.55, 2.2, 1.45, 'single terms\n$x_j$'); box(a, x, 0, 2.2, 1.45, 'pair terms $x_jx_k$\n(entanglement;\nleft out in control)', LO, CL, 7.5)
    box(a, 9.8, 0, 2.2, 3, 'overlap with the\nstate of a second\ncase = similarity', 'white', INK); a.text(12.4, 1.5, 'to a support\nvector machine', va='center', fontsize=8)
    a = A[1]; a.set_ylim(-.75, 3.3)
    for k in range(6): a.plot([1.2, 11.6], [.25 + .5 * k] * 2, color='#9c9c9c', lw=.8, zorder=1); a.text(1.05, .25 + .5 * k, f'$x_{6 - k}$', ha='right', va='center', fontsize=8)
    box(a, 2, 0, 1.9, 3, 'enter each\ninput as a\nrotation'); box(a, 4.3, 0, 1.9, 3, 'free rotation\nof each qubit\n(18 angles)'); box(a, 6.6, 0, 2.3, 3, 'ring of\ncontrolled-NOT\ngates (left out\nin control)', LO, CL)
    a.plot([1.75, 1.75, 9.15, 9.15], [-.15, -.35, -.35, -.15], color=SOFT, lw=1); a.text(5.45, -.6, 'four layers', ha='center', va='center', fontsize=8, color=SOFT)
    for k in range(6): meter(a, 9.8, .25 + .5 * k)
    a.text(11.75, 1.5, 'weighted sum\n= forecast', va='center', fontsize=8)
    a = A[2]; a.set_ylim(-.45, 2.75); a.plot([1.9, 13.2], [.5, .5], color='#9c9c9c', lw=.8, zorder=1); a.plot([1.9, 13.2], [1.75, 1.75], color='#9c9c9c', lw=.8, zorder=1); a.text(1.8, .5, 'memory\n(1 or 2 qubits)', ha='right', va='center', fontsize=8); a.text(1.8, 1.75, 'extra qubit', ha='right', va='center', fontsize=8)
    box(a, 2.4, .2, 2, 1.85, 'first question\nto the memory'); meter(a, 4.8, 1.75); box(a, 6.4, .2, 2.2, 1.85, 'second question,\nchosen from the\nfirst answer'); meter(a, 9, 1.75); box(a, 10.5, .2, 2.1, .6, 'final rotation', fs=8)
    for x0, x1, y1 in ((5.08, 7.5, 2.05), (9.28, 11.55, .8)): a.plot([x0, x0, x1], [1.99, 2.42, 2.42], color=INK, lw=.9, ls=(0, (3, 2))); a.annotate('', (x1, y1), (x1, 2.42), arrowprops=dict(arrowstyle='-|>', color=INK, lw=.9, ls=(0, (3, 2)), shrinkA=0, shrinkB=0, mutation_scale=8))
    a.text(6.3, 2.58, 'answer 1', ha='center', va='center', fontsize=8); a.text(10.4, 2.58, 'answers 1 and 2', ha='center', va='center', fontsize=8); a.text(7.5, -.25, 'the two answers together name the symbol: fall, steady, rise or big rise', ha='center', va='center', fontsize=8, color=SOFT); save(f, 1)
if __name__ == '__main__': [globals()[f'fig{n}']() for n in (sys.argv[1:] or '1234')]
