"""Renders every figure of the paper from figures/data/*.json to figures/pdf/*.pdf
(Times font, IEEE two column sizes, gain marks).  Usage: python render_figures.py"""
import json, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch
from matplotlib import font_manager

for f in ['/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf',
          '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf',
          '/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf']:
    if os.path.exists(f): font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'TeX Gyre Termes', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'axes.linewidth': 0.6})

PAL = [(0, .447, .698), (.835, .369, 0), (0, .62, .451), (.482, .196, .58), (.8, .475, .655), (.902, .624, 0), (.337, .706, .914), (.35, .35, .35)]
MK = ['o', 's', 'D', '^', 'v', 'p', '>', 'h']; LS = ['-', '--', '-.', ':', '-', '--', '-.', ':']
LAY = {'col': (3.5, 2.55, 8, 7), 'pair': (3.45, 2.5, 8, 7), 'trio': (2.36, 2.1, 7.5, 6.5), 'quad': (1.77, 1.9, 7, 6)}
GREY = (.4, .4, .4)


def g(d, k, v=None):
    return d[k] if k in d and d[k] is not None else v


def interp_y(s, xt, ax):
    X, Y = np.array(s['x'], float), np.array(s['y'], float)
    if ax.get_yscale() == 'log': return 10 ** np.interp(xt, X, np.log10(Y))
    return float(np.interp(xt, X, Y))


def cross_x(s, yt):
    X, Y = np.array(s['x'], float), np.array(s['y'], float)
    for k in range(len(X) - 1):
        if (Y[k] - yt) * (Y[k + 1] - yt) <= 0 and Y[k + 1] != Y[k]:
            return X[k] + (yt - Y[k]) * (X[k + 1] - X[k]) / (Y[k + 1] - Y[k])
    raise ValueError('no crossing')


def draw(S, odir):
    W, H, AFS, LFS = LAY[g(S, 'layout', 'col')]
    W = g(S, 'width_in', W); H = g(S, 'height_in', H)
    sc = AFS / 8; LW = 1.5 * max(sc, .85); MS = 5 * max(sc, .85)
    fig = plt.figure(figsize=(W, H))
    m = g(S, 'margins_in', [0.46, 0.40, 0.10, 0.08])
    ax = fig.add_axes([m[0] / W, m[1] / H, 1 - (m[0] + m[2]) / W, 1 - (m[1] + m[3]) / H])
    if g(S, 'xscale') == 'log': ax.set_xscale('log')
    if g(S, 'yscale') == 'log': ax.set_yscale('log')
    reg = {}; handles = []; nb = 0
    for s in S['series']:
        kind = g(s, 'kind', 'line')
        if kind not in ('ref', 'hline', 'vline', 'band'): nb += 1
        j = (max(nb, 1) - 1) % len(PAL)
        c = tuple(g(s, 'color', PAL[j])); mk = g(s, 'marker', MK[j]); ls = g(s, 'line', LS[j])
        if mk == 'none': mk = None
        lw = LW + (0.3 if g(s, 'proposed', False) else 0)
        mfc = 'white' if g(s, 'open', False) else c
        if kind in ('line', 'errorbar'):
            h, = ax.plot(s['x'], s['y'], color=c, ls=ls, marker=mk, lw=lw, ms=MS, mfc=mfc, mec=c, label=g(s, 'label', ''),
                         markevery=g(s, 'markevery', None), zorder=3 + (1 if g(s, 'proposed', False) else 0))
            if kind == 'errorbar':
                ax.errorbar(s['x'], s['y'], yerr=s['err'], fmt='none', ecolor=c, elinewidth=0.8, capsize=2)
            reg[g(s, 'id', g(s, 'label'))] = dict(s, c=c)
            if g(s, 'label'): handles.append(h)
        elif kind == 'band':
            ax.fill_between(s['x'], s['lo'], s['hi'], color=c, alpha=g(s, 'alpha', .15), lw=0)
        elif kind == 'scatter':
            h = ax.scatter(s['x'], s['y'], s=g(s, 'size', 10), color=c, marker=mk or 'o', alpha=g(s, 'alpha', .7),
                           edgecolors='none', label=g(s, 'label', ''), zorder=2)
            if g(s, 'label'): handles.append(h)
        elif kind == 'point':   # one method: mean with 95% CI bars in x and y, short tag next to it
            ax.errorbar(s['x'], s['y'], xerr=g(s, 'xerr', None), yerr=g(s, 'yerr', None), fmt='none', ecolor=c,
                        elinewidth=0.6, capsize=1.5, alpha=0.45, zorder=2)
            h, = ax.plot([s['x']], [s['y']], ls='none', marker=mk or 'o', ms=MS + 0.6 + (0.8 if g(s, 'proposed', False) else 0),
                         mfc=mfc, mec=c, color=c, label=g(s, 'label', ''), zorder=4)
            if g(s, 'tag'):
                dx, dy = g(s, 'tag_off', [1.5, 1.5])
                ax.text(s['x'] + dx, s['y'] + dy, s['tag'], fontsize=AFS - 1, color=c, ha=g(s, 'tag_ha', 'left'),
                        va='center', zorder=5, fontweight='bold' if g(s, 'proposed', False) else 'normal')
            reg[g(s, 'id', g(s, 'label'))] = dict(s, x=[s['x']], y=[s['y']], c=c)
            if g(s, 'label'): handles.append(h)
        elif kind == 'bar':     # one bar series; grouped bars use x offsets and a common width
            h = ax.bar(s['x'], s['y'], width=g(s, 'width', 0.38), color=c if not g(s, 'open', False) else 'white',
                       edgecolor=c if g(s, 'open', False) else 'k', linewidth=0.5 if not g(s, 'open', False) else 1.1,
                       hatch=g(s, 'hatch', None), label=g(s, 'label', ''), zorder=3)
            if g(s, 'values', False):
                for xv, yv in zip(s['x'], s['y']):
                    ax.text(xv, yv + g(s, 'value_gap', 1.2), g(s, 'value_fmt', '%.1f') % yv, ha='center', va='bottom',
                            fontsize=AFS - 2.2, color='k' if not g(s, 'open', False) else c, rotation=g(s, 'value_rot', 90), zorder=6)
            reg[g(s, 'id', g(s, 'label'))] = dict(s, c=c)
            if g(s, 'label'): handles.append(h)
        elif kind == 'ref':
            h, = ax.plot(s['x'], s['y'], color=g(s, 'color', GREY), ls=g(s, 'line', ':'), lw=1.1 * max(sc, .85),
                         label=g(s, 'label', ''))
            if g(s, 'label'): handles.append(h)
        elif kind == 'hline':
            h = ax.axhline(s['y'], color=g(s, 'color', GREY), ls=g(s, 'line', '--'), lw=1.4 * max(sc, .85), label=g(s, 'label', ''))
            if g(s, 'label'): handles.append(h)
        elif kind == 'vline':
            ax.axvline(s['x'], color=g(s, 'color', GREY), ls=g(s, 'line', ':'), lw=1.1 * max(sc, .85))
    if 'xlim' in S: ax.set_xlim(S['xlim'])
    if 'ylim' in S: ax.set_ylim(S['ylim'])
    if 'xticks' in S: ax.set_xticks(S['xticks'])
    if 'yticks' in S: ax.set_yticks(S['yticks'])
    if 'xticklabels' in S: ax.set_xticklabels(S['xticklabels'], rotation=g(S, 'xtickrot', 0), ha='right' if g(S, 'xtickrot', 0) else 'center',
                                              rotation_mode='anchor')
    for b in g(S, 'brackets', []):   # group bracket above bars, e.g. the proposed methods
        ax.plot([b['x0'], b['x0'], b['x1'], b['x1']], [b['y'] - b.get('h', 2), b['y'], b['y'], b['y'] - b.get('h', 2)],
                color=b.get('color', 'k'), lw=0.8, zorder=6, clip_on=False)
        ax.text((b['x0'] + b['x1']) / 2, b['y'] + 0.6, b['text'], ha='center', va='bottom', fontsize=AFS - 0.5,
                color=b.get('color', 'k'), fontweight='bold', zorder=6)
    ax.set_xlabel(g(S, 'xlabel', ''), fontsize=AFS); ax.set_ylabel(g(S, 'ylabel', ''), fontsize=AFS)
    ax.tick_params(direction='in', labelsize=AFS, length=3, width=0.6, top=True, right=True)
    ax.grid(True, color=(.15, .15, .15), alpha=0.15, lw=0.5); ax.set_axisbelow(True)
    for a in g(S, 'annotations', []):
        ax.text(a['x'], a['y'], a['text'], fontsize=AFS - .5, color=g(a, 'color', GREY),
                style='italic' if g(a, 'italic', True) else 'normal', ha=g(a, 'halign', 'center'))
    gains(ax, S, reg, AFS, sc)
    if handles:
        place_legend(ax, handles, LFS, g(S, 'legend', 'auto'), g(S, 'legend_cols', 1), g(S, 'lock_ylim', False))
        if g(S, 'legend_bbox') and ax.get_legend() is not None:   # manual nudge of the legend anchor (axes units)
            ax.get_legend().set_bbox_to_anchor(tuple(S['legend_bbox']), transform=ax.transAxes)
    os.makedirs(odir, exist_ok=True)
    fig.savefig(os.path.join(odir, S['name'] + '.pdf'))
    if g(S, 'png', False): fig.savefig(os.path.join(odir, S['name'] + '.png'), dpi=600)
    plt.close(fig); print('  ', S['name'])


def gains(ax, S, reg, AFS, sc):
    for gg in g(S, 'gains', []):
        t = g(gg, 'type', 'xgap')
        if t in ('xgap', 'ygap'):
            A, B = reg[gg['from']], reg[gg['to']]; c = g(gg, 'color', A['c'])
            if t == 'ygap':
                xt = gg['at']; ya, yb = interp_y(A, xt, ax), interp_y(B, xt, ax)
                p1, p2 = (xt, ya), (xt, yb); unit = g(gg, 'unit', 'diff')
                val = abs(ya - yb) if unit == 'diff' else (ya / yb if unit == 'ratio' else 100 * (ya - yb) / abs(yb))
                fmt = g(gg, 'fmt', {'diff': '%.2g', 'ratio': '%.1f$\\times$', 'percent': '+%.0f%%'}[unit])
            else:
                yt = gg['at']; xa, xb = cross_x(A, yt), cross_x(B, yt); p1, p2 = (xa, yt), (xb, yt)
                val = abs(xb - xa); fmt = g(gg, 'fmt', '%.1f dB')
                ax.axhline(yt, color=(.55, .55, .55), ls=':', lw=0.6)
            txt = g(gg, 'text', fmt % val)
            ax.annotate('', xy=p2, xytext=p1, arrowprops=dict(arrowstyle='<->' if g(gg, 'arrow', 'both') == 'both' else '->',
                        color=c, lw=0.9 * max(sc, .85), shrinkA=0, shrinkB=0, mutation_scale=7))
            mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
            pos = g(gg, 'pos', 'right' if t == 'ygap' else 'above')
            off = {'right': (4, 0), 'left': (-4, 0), 'above': (0, 3), 'below': (0, -3)}[pos]
            ha = {'right': 'left', 'left': 'right', 'above': 'center', 'below': 'center'}[pos]
            va = {'right': 'center', 'left': 'center', 'above': 'bottom', 'below': 'top'}[pos]
            ax.annotate(txt, (mx, my), xytext=off, textcoords='offset points', ha=ha, va=va, color=c,
                        fontsize=AFS - .5, fontweight='bold', zorder=12,
                        bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none', alpha=0.85))
        elif t == 'ellipse':
            c = g(gg, 'color', (.15, .15, .15))
            if 'members' in gg:
                ys = [interp_y(reg[mm], gg['at'], ax) for mm in gg['members']]
                cx, cy = gg['at'], (min(ys) + max(ys)) / 2
                yl = ax.get_ylim(); xl = ax.get_xlim()
                hgt = (max(ys) - min(ys)) + g(gg, 'pad', .05) * (yl[1] - yl[0]) * 2
                wid = g(gg, 'width', .05) * (xl[1] - xl[0]) * 2
            else:
                cx, cy = gg['center']; wid, hgt = gg['size']
            ax.add_patch(Ellipse((cx, cy), wid, hgt, angle=g(gg, 'angle', 0), fill=False, ec=c, lw=g(gg, 'lw', .8), zorder=6))
            if 'text' in gg:
                if 'text_at' in gg:
                    ax.annotate(gg['text'], xy=(cx, cy + (hgt / 2 if gg['text_at'][1] > cy else -hgt / 2)), xytext=gg['text_at'],
                                fontsize=AFS - .5, color=c, ha=g(gg, 'ha', 'center'), va='center', fontweight=g(gg, 'weight', 'bold'),
                                arrowprops=dict(arrowstyle='-', color=c, lw=0.5, shrinkA=1, shrinkB=0))
                else:
                    ax.text(cx, cy + hgt / 2, gg['text'], fontsize=AFS - .5, color=c, ha='center', va='bottom', fontweight='bold')
        elif t == 'callout':
            c = g(gg, 'color', (.15, .15, .15))
            ax.annotate(gg['text'], xy=gg['point'], xytext=gg['text_at'], fontsize=AFS - .5, color=c, fontweight='bold' if g(gg, 'bold', True) else 'normal',
                        ha=g(gg, 'ha', 'center'), va='center', arrowprops=dict(arrowstyle='->', color=c, lw=0.8, shrinkA=2, shrinkB=1, mutation_scale=7))
        elif t == 'fill':
            A, B = reg[gg['from']], reg[gg['to']]; c = np.array(g(gg, 'color', A['c']))
            x = np.linspace(max(min(A['x']), min(B['x'])), min(max(A['x']), max(B['x'])), 100)
            ya = np.interp(x, A['x'], A['y']); yb = np.interp(x, B['x'], B['y'])
            ax.fill_between(x, ya, yb, color=1 - g(gg, 'alpha', .15) * (1 - c), lw=0, zorder=1)


def place_legend(ax, handles, LFS, pref, ncol, lock):
    cands = ['upper right', 'upper left', 'lower left', 'lower right', 'upper center', 'lower center'] if pref == 'auto' else [pref]
    fig = ax.figure
    def overlap(lg):
        fig.canvas.draw(); bb = lg.get_window_extent(); n = 0
        inv = ax.transData
        for ln in ax.get_lines() + [c for c in ax.collections]:
            try:
                if hasattr(ln, 'get_xydata'): xy = np.asarray(ln.get_xydata(), float)
                else: xy = np.asarray(ln.get_offsets(), float)
            except Exception: continue
            if len(xy) == 0: continue
            if len(xy) > 1 and hasattr(ln, 'get_xydata'):
                t = np.linspace(0, 1, 15)[:, None]
                xy = np.concatenate([xy[i] + t * (xy[i + 1] - xy[i]) for i in range(len(xy) - 1)])
            try: P = inv.transform(xy)
            except Exception: continue
            n += np.sum((P[:, 0] > bb.x0 - 4) & (P[:, 0] < bb.x1 + 4) & (P[:, 1] > bb.y0 - 4) & (P[:, 1] < bb.y1 + 4))
        for tx in ax.texts:
            e = tx.get_window_extent()
            if e.x0 < bb.x1 and bb.x0 < e.x1 and e.y0 < bb.y1 and bb.y0 < e.y1: n += 50
        for p in ax.patches:
            e = p.get_window_extent()
            if e.x0 < bb.x1 and bb.x0 < e.x1 and e.y0 < bb.y1 and bb.y0 < e.y1: n += 50
        return n
    best = None
    for cnd in cands:
        lg = ax.legend(handles=handles, loc=cnd, fontsize=LFS, frameon=True, fancybox=False, edgecolor='k', framealpha=1,
                       ncol=ncol, handlelength=2.2, borderpad=0.35, labelspacing=0.25, handletextpad=0.5, columnspacing=0.8)
        lg.get_frame().set_linewidth(0.5)
        n = overlap(lg)
        if best is None or n < best[0]: best = (n, cnd)
        if n == 0: break
    lg = ax.legend(handles=handles, loc=best[1], fontsize=LFS, frameon=True, fancybox=False, edgecolor='k', framealpha=1,
                   ncol=ncol, handlelength=2.2, borderpad=0.35, labelspacing=0.25, handletextpad=0.5, columnspacing=0.8)
    lg.get_frame().set_linewidth(0.5); lg.set_zorder(10)
    it = 0
    while not lock and overlap(lg) > 0 and it < 10:
        yl = ax.get_ylim(); r = 0.12 * (yl[1] - yl[0])
        ax.set_ylim(yl[0], yl[1] + r) if 'upper' in best[1] else ax.set_ylim(yl[0] - r, yl[1]); it += 1


if __name__ == '__main__':
    import paths as P
    ddir = sys.argv[1] if len(sys.argv) > 1 else P.FIGDATA
    odir = sys.argv[2] if len(sys.argv) > 2 else P.FIGOUT
    for f in sorted(glob.glob(os.path.join(ddir, '*.json'))):
        draw(json.load(open(f)), odir)
