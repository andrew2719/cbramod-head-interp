#!/usr/bin/env python3
"""Methodology figures for the paper: three simple block diagrams on one shared model skeleton.

    python paper/methodology_figures/methodology_diagrams.py        # conda env `ml`; writes the three PNGs next to this file

    fig_method_1_ablation.png            zero / mean ablation: one component replaced by 0 or by its training mean μ
    fig_method_2_causal_tracing.png      clean, corrupted and restored runs
    fig_method_3_activation_patching.png source and base runs, one activation copied across, small same-class control

Skeleton (CBraMod as the representative model): EEG input -> encoder -> transformer block (attention heads, FFN) x 12 ->
readout. Pure drawing: nothing is computed and no result file is read. Drawn at print size (7.0 in wide); a layout check
reports any label that overlaps another label or leaves the canvas.
"""
from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon  # noqa: E402

HERE = Path(__file__).resolve().parent

# ---- colours (shared by the three figures) ----------------------------------------------------------------------------
INK = '#34434B'          # text, outlines, data flow
MUTED = '#6B7880'        # secondary text
WHITE = '#FFFFFF'
EDGE = '#5B6B73'         # box outlines
ATTN, ATTN_CELL = '#DCE6EC', '#8CA8BC'    # attention block, one head (slate blue)
FFN = '#E0D7CA'                           # FFN (sand)
REPLACED = '#C28D7C'                      # replaced / noise (terracotta)
CORRUPT, CORRUPT_EDGE = '#F1DED7', '#C9A193'   # activations computed from a corrupted input (light terracotta)
CLEAN, CLEAN_DARK, CLEAN_LIGHT = '#A6B9A1', '#5F7A58', '#E3EBE1'   # clean activation copied in (sage)

FS, FS_SMALL = 8.0, 7.0
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'DejaVu Sans'], 'font.size': FS,
                     'savefig.dpi': 600, 'figure.facecolor': WHITE})

# ---- shared geometry (inches) -------------------------------------------------------------------------------------------
W = 7.0
X = dict(label=0.74, in0=0.84, in1=1.30, enc0=1.48, enc1=2.18, noise=2.38, blk0=2.58, att0=2.72, att1=3.82, ffn0=4.02,
         ffn1=4.64, blk1=5.04, ro0=5.24, ro1=5.90, out0=6.06, out1=6.98)
H = 0.50                         # component box height
PAD_TOP, PAD_BOTTOM = 0.22, 0.10  # transformer-block frame around its components
CELL_W, CELL_H, CELL_GAP, CELL_Y = 0.15, 0.15, 0.065, 0.08   # attention heads, drawn in the lower half of the block
SELECTED = 2                     # the head used in the examples (third cell)


def cell_x(k):
    return X['att0'] + 0.13 + k * (CELL_W + CELL_GAP)


class Canvas:
    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(W, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, h)
        self.ax.axis('off')
        self.texts = []

    def box(self, x0, y0, x1, y1, fc=WHITE, ec=EDGE, lw=0.8, r=0.05, ls='-', z=2):
        p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
        self.ax.add_patch(p)
        return p

    def text(self, x, y, s, size=FS, ha='center', va='center', color=INK, weight='normal', style='normal', z=6):
        t = self.ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, fontweight=weight, fontstyle=style, zorder=z)
        self.texts.append(t)
        return t

    def line(self, xs, ys, color=INK, lw=0.9, z=1, ls='-', halo=False):
        ln, = self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle='butt', solid_joinstyle='round')
        if halo:
            ln.set_path_effects([pe.Stroke(linewidth=lw + 3.2, foreground=WHITE), pe.Normal()])
        return ln

    def head(self, x, y, color=INK, size=0.065, direction='right', z=5):
        """Filled arrowhead whose tip is at (x, y)."""
        d = {'right': (-1, 0), 'left': (1, 0), 'down': (0, 1), 'up': (0, -1)}[direction]
        bx, by = x + d[0] * size, y + d[1] * size
        px, py = -d[1] * size * 0.55, d[0] * size * 0.55
        self.ax.add_patch(Polygon([(x, y), (bx + px, by + py), (bx - px, by - py)], closed=True, fc=color, ec=color, lw=0.3, zorder=z))

    def check(self, name):
        """Report labels that overlap each other or leave the canvas (inches)."""
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        boxes = [(t, t.get_window_extent(r).transformed(self.fig.dpi_scale_trans.inverted())) for t in self.texts if t.get_text().strip()]
        problems = []
        for i, (t, b) in enumerate(boxes):
            if b.x0 < 0.01 or b.y0 < 0.01 or b.x1 > W - 0.01 or b.y1 > self.h - 0.01:
                problems.append(f'outside the canvas: {t.get_text()!r}')
            for t2, b2 in boxes[i + 1:]:
                if b.x0 < b2.x1 and b2.x0 < b.x1 and b.y0 < b2.y1 and b2.y0 < b.y1:
                    problems.append(f'overlap: {t.get_text()!r} / {t2.get_text()!r}')
        print(f'  {name}: ' + ('layout ok' if not problems else '; '.join(problems)))
        return not problems

    def save(self, stem):
        ok = self.check(stem)
        self.fig.savefig(HERE / f'{stem}.png', dpi=600, facecolor=WHITE)
        plt.close(self.fig)
        return ok


def eeg_icon(c, y, label):
    c.box(X['in0'], y, X['in1'], y + H, fc=WHITE)
    xs = np.linspace(X['in0'] + 0.06, X['in1'] - 0.06, 60)
    for k, yy in enumerate((y + 0.36, y + 0.25, y + 0.14)):
        c.line(xs, yy + 0.035 * np.sin(xs * (38 + 9 * k) + k) * np.cos(xs * 7 + k), color=MUTED, lw=0.6, z=3)
    if label:
        c.text((X['in0'] + X['in1']) / 2, y + H + 0.1, 'EEG', size=FS_SMALL, color=MUTED)


def run(c, y, row_label=None, labels=False, corrupt=False, noise=False, noise_label=False, head=None, ffn=None,
        output=None, out_fc=WHITE, out_ec=EDGE, flow_from=None, flow_color=None):
    """One forward run with its lower box edge at y.
    head / ffn: None, 'replaced', 'source' (outlined: the activation taken from this run) or 'copied' (clean activation put in).
    flow_from: x from which the data-flow line takes flow_color (e.g. a modified signal propagating)."""
    yc = y + H / 2
    frame_y0, frame_y1 = y - PAD_BOTTOM, y + H + PAD_TOP
    # data flow line behind the boxes, arrowheads at the entries
    start = X['in1']
    if noise:
        c.line([start, X['noise']], [yc, yc])
        c.line([X['noise'], X['out0']], [yc, yc], color=REPLACED, lw=1.0)
    else:
        c.line([start, X['out0']], [yc, yc])
    if flow_from is not None:
        c.line([flow_from, X['out0']], [yc, yc], color=flow_color, lw=1.4, z=1.5)
    for x in (X['enc0'], X['att0'], X['ffn0'], X['ro0'], X['out0']):
        c.head(x, yc, color=(REPLACED if noise and x > X['noise'] else flow_color if flow_from is not None and x > flow_from else INK))
    if row_label:
        c.text(X['label'], yc, row_label, size=FS, ha='right', weight='bold')
    eeg_icon(c, y, labels)
    # encoder
    c.box(X['enc0'], y, X['enc1'], y + H, fc=WHITE)
    if labels:
        c.text((X['enc0'] + X['enc1']) / 2, yc, 'Encoder')
    if noise:
        c.ax.add_patch(Circle((X['noise'], yc), 0.085, fc=REPLACED, ec=WHITE, lw=0.9, zorder=5))
        c.text(X['noise'], yc - 0.005, '+', size=9, color=WHITE, weight='bold', z=7)
        if noise_label:
            c.text(X['noise'], yc + 0.19, 'noise', size=FS_SMALL, color=REPLACED, weight='bold')
    # transformer block: attention heads and FFN, repeated x 12
    c.box(X['blk0'], frame_y0, X['blk1'], frame_y1, fc='none', ec=MUTED, lw=0.7, ls=(0, (3, 2)), r=0.08, z=1)
    if labels:
        c.text(X['blk1'] - 0.08, y + H + PAD_TOP / 2 + 0.005, 'Transformer block × 12', size=FS_SMALL, ha='right', color=MUTED)
    c.box(X['att0'], y, X['att1'], y + H, fc=CORRUPT if corrupt else ATTN, ec=CORRUPT_EDGE if corrupt else EDGE)
    if labels:
        c.text((X['att0'] + X['att1']) / 2, y + 0.355, 'Attention heads', size=FS_SMALL)
    for k in range(4):
        fc, ec, lw = (CORRUPT_EDGE, CORRUPT_EDGE, 0.6) if corrupt else (ATTN_CELL, ATTN_CELL, 0.6)
        if k == SELECTED and head == 'replaced':
            fc, ec, lw = REPLACED, INK, 1.0
        elif k == SELECTED and head == 'copied':
            fc, ec, lw = CLEAN, CLEAN_DARK, 1.2
        elif k == SELECTED and head == 'source':
            fc, ec, lw = CLEAN, CLEAN_DARK, 1.2
        c.box(cell_x(k), y + CELL_Y, cell_x(k) + CELL_W, y + CELL_Y + CELL_H, fc=fc, ec=ec, lw=lw, r=0.02, z=3)
    c.text(cell_x(4) + 0.045, y + CELL_Y + CELL_H / 2 + 0.02, '…', size=FS, color=MUTED)
    ffc, fec, flw = (CORRUPT, CORRUPT_EDGE, 0.8) if corrupt else (FFN, EDGE, 0.8)
    if ffn == 'copied':
        ffc, fec, flw = CLEAN, CLEAN_DARK, 1.3
    elif ffn == 'source':
        ffc, fec, flw = FFN, CLEAN_DARK, 1.6
    c.box(X['ffn0'], y, X['ffn1'], y + H, fc=ffc, ec=fec, lw=flw)
    if labels:
        c.text((X['ffn0'] + X['ffn1']) / 2, yc, 'FFN')
    # readout and output
    c.box(X['ro0'], y, X['ro1'], y + H, fc=CORRUPT if corrupt else WHITE, ec=CORRUPT_EDGE if corrupt else EDGE)
    if labels:
        c.text((X['ro0'] + X['ro1']) / 2, yc, 'Readout')
    if output:
        c.box(X['out0'], y + 0.08, X['out1'], y + H - 0.08, fc=out_fc, ec=out_ec, lw=0.7, r=0.12)
        c.text((X['out0'] + X['out1']) / 2, yc, output, size=FS_SMALL)
    return dict(yc=yc, y=y, frame_y0=frame_y0, frame_y1=frame_y1, head_x=cell_x(SELECTED) + CELL_W / 2,
                head_y0=y + CELL_Y, head_y1=y + CELL_Y + CELL_H)


def swatch(c, x, y, fc, ec, label, w=0.16, h=0.11):
    c.box(x, y - h / 2, x + w, y + h / 2, fc=fc, ec=ec, lw=0.7, r=0.02)
    t = c.text(x + w + 0.06, y, label, size=FS_SMALL, ha='left', color=INK)
    c.fig.canvas.draw()
    return t.get_window_extent(c.fig.canvas.get_renderer()).transformed(c.fig.dpi_scale_trans.inverted()).x1 + 0.22


# ==== figure 1: zero / mean ablation =====================================================================================
def fig_ablation():
    c = Canvas(1.62)
    y = 0.62
    r = run(c, y, row_label='Ablated', labels=True, head='replaced', output='prediction', flow_from=cell_x(SELECTED) + CELL_W, flow_color=REPLACED)
    # replacement value, below the block, pointing into the selected head
    bx = r['head_x']
    c.box(bx - 0.33, 0.06, bx + 0.33, 0.33, fc=WHITE, ec=REPLACED, lw=1.1, r=0.06)
    c.text(bx, 0.195, '0  or  μ', size=FS, weight='bold', color=INK)
    c.line([bx, bx], [0.33, r['head_y0'] - 0.07], color=REPLACED, lw=1.1, z=4)
    c.head(bx, r['head_y0'] - 0.005, color=REPLACED, direction='up')
    c.text(bx + 0.45, 0.195, 'zero ablation: 0     mean ablation: μ = mean over training trials', size=FS_SMALL, ha='left', color=MUTED)
    # the forward pass simply continues with the modified output
    c.text((X['ro0'] + X['out1']) / 2, y + H + 0.12, 'forward pass continues as usual', size=FS_SMALL, color=MUTED, style='italic')
    return c.save('fig_method_1_ablation')


# ==== figure 2: causal tracing ============================================================================================
def fig_tracing():
    pitch = 1.08
    c = Canvas(3.6)
    ys = [2.62, 2.62 - pitch, 2.62 - 2 * pitch]
    clean = run(c, ys[0], row_label='Clean', labels=True, ffn='source', output='correct')
    corr = run(c, ys[1], row_label='Corrupted', corrupt=True, noise=True, noise_label=True, output='degraded', out_fc=CORRUPT, out_ec=CORRUPT_EDGE)
    rest = run(c, ys[2], row_label='Restored', corrupt=True, noise=True, ffn='copied', output='recovered?', out_fc=CLEAN_LIGHT, out_ec=CLEAN_DARK)
    # one clean activation (the FFN output of the same block) put back into the corrupted run
    lane, dy = X['ffn1'] + 0.2, 0.13
    c.line([X['ffn1'], lane, lane, X['ffn1'] + 0.07], [clean['yc'] - dy, clean['yc'] - dy, rest['yc'] - dy, rest['yc'] - dy], color=CLEAN_DARK, lw=1.5, z=4, halo=True)
    c.head(X['ffn1'] + 0.005, rest['yc'] - dy, color=CLEAN_DARK, direction='left', size=0.075)
    c.text(lane + 0.08, (corr['frame_y0'] + rest['frame_y1']) / 2, 'restore the clean activation', size=FS_SMALL, ha='left', color=CLEAN_DARK, weight='bold')
    # legend
    x = X['enc0']
    x = swatch(c, x, 0.16, REPLACED, REPLACED, 'noise added to the embedding')
    x = swatch(c, x, 0.16, CORRUPT, CORRUPT_EDGE, 'corrupted activations')
    swatch(c, x, 0.16, CLEAN, CLEAN_DARK, 'clean activation (restored)')
    return c.save('fig_method_2_causal_tracing')


# ==== figure 3: activation patching ==========================================================================================
def fig_patching():
    pitch = 1.12
    c = Canvas(3.18)
    ys = [2.18, 2.18 - pitch]
    src = run(c, ys[0], row_label='Source\nclass A', labels=True, head='source', output='class A')
    base = run(c, ys[1], row_label='Base\nclass B', head='copied', output='B → A?', out_fc=CLEAN_LIGHT, out_ec=CLEAN_DARK,
               flow_from=cell_x(SELECTED) + CELL_W, flow_color=CLEAN_DARK)
    # the selected activation copied from the source run into the base run
    x = src['head_x']
    c.line([x, x], [src['head_y0'], base['head_y1'] + 0.07], color=CLEAN_DARK, lw=1.5, z=4, halo=True)
    c.head(x, base['head_y1'] + 0.005, color=CLEAN_DARK, direction='down', size=0.075)
    c.text(x + 0.09, (src['frame_y0'] + base['frame_y1']) / 2, 'copy', size=FS_SMALL, ha='left', color=CLEAN_DARK, weight='bold')
    # small same-class control
    x0, x1, y0, y1 = 3.62, W - 0.02, 0.04, 0.62
    c.box(x0, y0, x1, y1, fc='#FBFBFA', ec=MUTED, lw=0.6, ls=(0, (3, 2)), r=0.06, z=0)
    c.text(x0 + 0.1, y1 - 0.13, 'Control: same-class donor', size=FS_SMALL, ha='left', weight='bold')
    yy = y0 + 0.2
    c.box(x0 + 0.12, yy - 0.1, x0 + 0.98, yy + 0.1, fc=WHITE, ec=EDGE, lw=0.7, r=0.08)
    c.text(x0 + 0.55, yy, 'donor, class B', size=FS_SMALL)
    c.line([x0 + 0.98, x0 + 1.30], [yy, yy], color=CLEAN_DARK, lw=1.3, z=4)
    c.head(x0 + 1.37, yy, color=CLEAN_DARK, size=0.07)
    c.text(x0 + 1.17, yy + 0.12, 'copy', size=6.5, color=CLEAN_DARK, weight='bold')
    c.box(x0 + 1.38, yy - 0.1, x0 + 2.18, yy + 0.1, fc=WHITE, ec=EDGE, lw=0.7, r=0.08)
    c.text(x0 + 1.78, yy, 'base, class B', size=FS_SMALL)
    c.text(x0 + 2.27, yy, 'no shift expected', size=FS_SMALL, ha='left', color=MUTED, style='italic')
    # legend
    swatch(c, X['enc0'], 0.30, CLEAN, CLEAN_DARK, 'activation copied from the source run')
    return c.save('fig_method_3_activation_patching')


if __name__ == '__main__':
    ok = [fig_ablation(), fig_tracing(), fig_patching()]
    print('all layouts ok' if all(ok) else 'layout problems reported above')
