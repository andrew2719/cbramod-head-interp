#!/usr/bin/env python3
"""Methodology figures for the paper: three simple block diagrams on one shared model skeleton.

    python paper/methodology_figures/methodology_diagrams.py        # conda env `ml`; writes the three PNGs next to this file

    fig_method_1_ablation.png            zero / mean ablation: one head's output replaced by 0 or by its training mean
    fig_method_2_causal_tracing.png      clean, corrupted and restored runs
    fig_method_3_activation_patching.png one head's output copied from a source trial into a base trial of another class
                                         (a primary direction: both fists into both feet); the base trial's prediction
                                         moves toward the source class. Control: a donor of the base trial's own class.

Skeleton (CBraMod as the representative model): EEG -> encoder -> transformer block (attention heads, FFN) x 12 -> readout,
with every box labelled in every run. Times-style serif type (Nimbus Roman; STIX for symbols) to match the paper text.
Pure drawing: nothing is computed and no result file is read; the prediction scales in figure 3 are schematic (no values).
Drawn at print size (7.0 in, full text width). A layout check reports labels that overlap, leave the canvas or are crossed
by an annotation arrow.
"""
from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

HERE = Path(__file__).resolve().parent

# ---- colours (shared by the three figures) ----------------------------------------------------------------------------
INK = '#34434B'          # text, outlines, data flow
MUTED = '#6B7880'        # secondary text
WHITE = '#FFFFFF'
EDGE = '#5B6B73'         # box outlines
ATTN, ATTN_CELL = '#DCE6EC', '#8CA8BC'    # attention block, one head (slate blue)
FFN = '#E0D7CA'                           # FFN (sand)
REPLACED, REPLACED_TEXT = '#C28D7C', '#9A5F4E'   # replaced value / noise (terracotta), and its text colour
CORRUPT, CORRUPT_EDGE = '#F1DED7', '#C9A193'     # activations computed from a corrupted input (light terracotta)
CLEAN, CLEAN_DARK, CLEAN_LIGHT = '#A6B9A1', '#5F7A58', '#E3EBE1'   # clean / source activation and where it is put (sage)
SCALE = '#B4BDC2'        # schematic prediction scale (figure 3)
RULE = '#DCE0E3'         # separator

# ---- type: Times-style serif, as in the paper text ---------------------------------------------------------------------
FS, FS_SMALL, FS_ROW = 9.0, 8.0, 9.5
mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Nimbus Roman', 'Liberation Serif', 'STIXGeneral', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': FS, 'savefig.dpi': 600, 'figure.facecolor': WHITE})

# ---- shared geometry (inches) ------------------------------------------------------------------------------------------
W = 7.0
X = dict(label=0.78, in0=0.86, in1=1.30, enc0=1.42, enc1=2.00, noise=2.19, blk0=2.40, att0=2.51, att1=3.80, ffn0=3.96,
         ffn1=4.46, blk1=4.58, lane=4.68, ro0=4.88, ro1=5.48, out0=5.62, out1=6.98)
H = 0.50                          # component box height
PAD_TOP, PAD_BOTTOM = 0.24, 0.10  # transformer-block frame around its components
CELL_W = CELL_H = 0.13            # one attention head
CELL_GAP = 0.045
CELL_X0 = X['att0'] + 0.64        # heads on the right of the attention box, its label on the left
SELECTED = 1                      # the head used in the examples (middle cell)


def cell_x(k):
    return CELL_X0 + k * (CELL_W + CELL_GAP)


class Canvas:
    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(W, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, h)
        self.ax.axis('off')
        self.texts, self.guards = [], []

    def box(self, x0, y0, x1, y1, fc=WHITE, ec=EDGE, lw=0.8, r=0.05, ls='-', z=2):
        p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
        self.ax.add_patch(p)
        return p

    def text(self, x, y, s, size=FS, ha='center', va='center', color=INK, weight='normal', style='normal', z=6):
        t = self.ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, fontweight=weight, fontstyle=style, zorder=z, linespacing=1.05)
        self.texts.append(t)
        return t

    def line(self, xs, ys, color=INK, lw=0.9, z=1, ls='-', guard=False):
        """guard: an annotation line that must not cross any label (checked in check())."""
        self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle='butt', solid_joinstyle='round')
        if guard:
            self.guards.append(np.column_stack([xs, ys]).astype(float))

    def head(self, x, y, color=INK, size=0.065, direction='right', z=5):
        """Filled arrowhead whose tip is at (x, y)."""
        d = {'right': (-1, 0), 'left': (1, 0), 'down': (0, 1), 'up': (0, -1)}[direction]
        bx, by = x + d[0] * size, y + d[1] * size
        px, py = -d[1] * size * 0.55, d[0] * size * 0.55
        self.ax.add_patch(Polygon([(x, y), (bx + px, by + py), (bx - px, by - py)], closed=True, fc=color, ec=color, lw=0.3, zorder=z))

    def dot(self, x, y, r, fc, ec, lw=0.9, z=5):
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))

    def check(self, name):
        """Report labels that overlap each other, leave the canvas or are crossed by a guarded line (inches)."""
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
        for pts in self.guards:
            seg = np.concatenate([np.linspace(pts[k], pts[k + 1], 200) for k in range(len(pts) - 1)])
            for t, b in boxes:
                m = 0.03
                if np.any((seg[:, 0] > b.x0 - m) & (seg[:, 0] < b.x1 + m) & (seg[:, 1] > b.y0 - m) & (seg[:, 1] < b.y1 + m)):
                    problems.append(f'arrow crosses {t.get_text()!r}')
        print(f'  {name}: ' + ('layout ok' if not problems else '; '.join(problems)))
        return not problems

    def save(self, stem):
        ok = self.check(stem)
        self.fig.savefig(HERE / f'{stem}.png', dpi=600, facecolor=WHITE)
        plt.close(self.fig)
        return ok


def eeg_box(c, y, phase=0.0):
    c.box(X['in0'], y, X['in1'], y + H)
    c.text((X['in0'] + X['in1']) / 2, y + 0.375, 'EEG', size=FS_SMALL)
    xs = np.linspace(X['in0'] + 0.06, X['in1'] - 0.06, 80)
    for k, yy in enumerate((y + 0.225, y + 0.115)):
        c.line(xs, yy + 0.03 * np.sin(xs * (37 + 10 * k) + 2.1 * k + phase) * np.cos(xs * 6.5 + k + 0.7 * phase), color=MUTED, lw=0.6, z=3)


def run(c, y, label=None, sub=None, corrupt=False, noise=False, head=None, ffn=None, output=None, out_fc=WHITE,
        out_ec=EDGE, flow_from=None, flow_color=None, phase=0.0):
    """One forward run with its lower box edge at y; every component is labelled.
    head / ffn: None, 'replaced' (terracotta) or 'clean' (sage: a clean / source activation, where it is taken from or
    put in). output: text in a rounded box (None: the caller draws the output).
    flow_from: x from which the data-flow line takes flow_color (the modified signal moving on)."""
    yc = y + H / 2
    frame_y0, frame_y1 = y - PAD_BOTTOM, y + H + PAD_TOP
    # data flow behind the boxes, arrowheads at the entries
    if noise:
        c.line([X['in1'], X['noise']], [yc, yc])
        c.line([X['noise'], X['out0']], [yc, yc], color=REPLACED, lw=1.0)
    else:
        c.line([X['in1'], X['out0']], [yc, yc])
    if flow_from is not None:
        c.line([flow_from, X['out0']], [yc, yc], color=flow_color, lw=1.4, z=1.5)
    for x in (X['enc0'], X['att0'], X['ffn0'], X['ro0'], X['out0']):
        c.head(x, yc, color=flow_color if flow_from is not None and x > flow_from else REPLACED if noise and x > X['noise'] else INK)
    if label:
        c.text(X['label'], yc + (0.085 if sub else 0), label, size=FS_ROW, ha='right', weight='bold')
    if sub:
        c.text(X['label'], yc - 0.10, sub, size=FS_SMALL, ha='right', style='italic', color=MUTED)
    eeg_box(c, y, phase)
    c.box(X['enc0'], y, X['enc1'], y + H)
    c.text((X['enc0'] + X['enc1']) / 2, yc, 'Encoder')
    if noise:
        c.dot(X['noise'], yc, 0.07, REPLACED, WHITE)
        c.text(X['noise'], yc + 0.004, '+', size=10, color=WHITE, weight='bold', z=7)
        c.text(X['noise'], yc + 0.175, 'noise', size=FS_SMALL, style='italic', color=REPLACED_TEXT)
    # transformer block (attention heads, FFN), repeated 12 times
    c.box(X['blk0'], frame_y0, X['blk1'], frame_y1, fc='none', ec=MUTED, lw=0.7, ls=(0, (3, 2)), r=0.08, z=1)
    ty = y + H + PAD_TOP / 2 + 0.005
    c.text(X['blk0'] + 0.07, ty, 'Transformer block', size=FS_SMALL, ha='left', color=MUTED)
    c.text(X['blk1'] - 0.07, ty, '× 12', size=FS_SMALL, ha='right', color=MUTED)
    c.box(X['att0'], y, X['att1'], y + H, fc=CORRUPT if corrupt else ATTN, ec=CORRUPT_EDGE if corrupt else EDGE)
    c.text((X['att0'] + CELL_X0) / 2, yc, 'Attention\nheads', size=FS_SMALL + 0.5)
    for k in range(3):
        fc, ec, lw = (CORRUPT_EDGE, CORRUPT_EDGE, 0.6) if corrupt else (ATTN_CELL, ATTN_CELL, 0.6)
        if k == SELECTED and head == 'replaced':
            fc, ec, lw = REPLACED, INK, 1.0
        elif k == SELECTED and head == 'clean':
            fc, ec, lw = CLEAN, CLEAN_DARK, 1.2
        c.box(cell_x(k), yc - CELL_H / 2, cell_x(k) + CELL_W, yc + CELL_H / 2, fc=fc, ec=ec, lw=lw, r=0.02, z=3)
    c.text(cell_x(3) + 0.035, yc, '…', size=FS, color=MUTED)
    ffc, fec, flw = (CORRUPT, CORRUPT_EDGE, 0.8) if corrupt else (FFN, EDGE, 0.8)
    if ffn == 'clean':
        ffc, fec, flw = CLEAN, CLEAN_DARK, 1.3
    c.box(X['ffn0'], y, X['ffn1'], y + H, fc=ffc, ec=fec, lw=flw)
    c.text((X['ffn0'] + X['ffn1']) / 2, yc, 'FFN')
    # readout and output
    c.box(X['ro0'], y, X['ro1'], y + H, fc=CORRUPT if corrupt else WHITE, ec=CORRUPT_EDGE if corrupt else EDGE)
    c.text((X['ro0'] + X['ro1']) / 2, yc, 'Readout')
    if output:
        c.box(X['out0'], y + 0.08, X['out1'], y + H - 0.08, fc=out_fc, ec=out_ec, lw=0.7, r=0.12)
        c.text((X['out0'] + X['out1']) / 2, yc, output, style='italic')
    return dict(yc=yc, y=y, frame_y0=frame_y0, frame_y1=frame_y1, head_x=cell_x(SELECTED) + CELL_W / 2,
                head_y0=yc - CELL_H / 2, head_y1=yc + CELL_H / 2)


# ==== figure 1: zero / mean ablation =====================================================================================
def fig_ablation():
    c = Canvas(1.50)
    y = 0.60
    r = run(c, y, label='Ablated', head='replaced', output='prediction', flow_from=cell_x(SELECTED) + CELL_W, flow_color=REPLACED)
    # the replacement value, below the block, pointing into the selected head
    bx = r['head_x']
    c.box(bx - 0.30, 0.07, bx + 0.30, 0.33, fc=WHITE, ec=REPLACED, lw=1.1, r=0.06)
    c.text(bx, 0.20, r'$0$  or  $\mu$', size=FS + 1)
    c.line([bx, bx], [0.33, r['head_y0'] - 0.065], color=REPLACED, lw=1.1, z=4, guard=True)
    c.head(bx, r['head_y0'] - 0.005, color=REPLACED, direction='up')
    c.text(bx + 0.42, 0.20, r'$\mu$: mean over training trials', size=FS_SMALL, ha='left', style='italic', color=MUTED)
    c.text((X['ro0'] + X['out1']) / 2, y + H + 0.12, 'forward pass continues', size=FS_SMALL, style='italic', color=MUTED)
    return c.save('fig_method_1_ablation')


# ==== figure 2: causal tracing ============================================================================================
def fig_tracing():
    pitch = 1.08
    c = Canvas(3.10)
    ys = [0.14 + 2 * pitch, 0.14 + pitch, 0.14]
    clean = run(c, ys[0], label='Clean', ffn='clean', output='correct')
    corr = run(c, ys[1], label='Corrupted', corrupt=True, noise=True, output='degraded', out_fc=CORRUPT, out_ec=CORRUPT_EDGE)
    rest = run(c, ys[2], label='Restored', corrupt=True, noise=True, ffn='clean', output='recovered?', out_fc=CLEAN_LIGHT, out_ec=CLEAN_DARK)
    # one clean activation (the FFN output of the same block) put back into the corrupted run
    dy = 0.13
    c.line([X['ffn1'], X['lane'], X['lane'], X['ffn1'] + 0.07], [clean['yc'] - dy, clean['yc'] - dy, rest['yc'] - dy, rest['yc'] - dy],
           color=CLEAN_DARK, lw=1.5, z=4, guard=True)
    c.head(X['ffn1'] + 0.005, rest['yc'] - dy, color=CLEAN_DARK, direction='left', size=0.075)
    c.text(X['lane'] + 0.09, (corr['frame_y0'] + rest['frame_y1']) / 2, 'restore the clean activation', size=FS_SMALL + 0.5, ha='left',
           style='italic', color=CLEAN_DARK)
    return c.save('fig_method_2_causal_tracing')


# ==== figure 3: activation patching ==========================================================================================
def prediction_scale(c, yc, frac, note):
    """Schematic scale from the base class (left) to the source class (right). Open circle: the base trial as it is;
    sage circle: the base trial with the copied head output. No values."""
    x0, x1 = X['out0'] + 0.20, X['out1'] - 0.27
    c.line([x0, x1], [yc, yc], color=SCALE, lw=1.4, z=2)
    for x in (x0, x1):
        c.line([x, x], [yc - 0.045, yc + 0.045], color=SCALE, lw=1.0, z=2)
    c.text(x0, yc - 0.14, 'both feet', size=FS_SMALL, style='italic', color=MUTED)
    c.text(x1, yc - 0.14, 'both fists', size=FS_SMALL, style='italic', color=MUTED)
    xa = x0 + frac * (x1 - x0)
    if frac > 0:
        c.dot(x0, yc, 0.042, WHITE, MUTED, z=4)
        c.ax.add_patch(FancyArrowPatch((x0 + 0.03, yc + 0.06), (xa - 0.03, yc + 0.065), arrowstyle='-|>', mutation_scale=7,
                                       color=CLEAN_DARK, lw=1.1, connectionstyle='arc3,rad=-0.35', shrinkA=0, shrinkB=0, zorder=4))
    c.dot(xa, yc, 0.05, CLEAN, CLEAN_DARK, lw=1.0)
    if note:
        c.text((x0 + xa) / 2, yc + 0.24, note, size=FS_SMALL + 0.5, style='italic', color=CLEAN_DARK)


def fig_patching():
    pitch, yb = 1.16, 0.72
    c = Canvas(2.68)
    src = run(c, yb + pitch, label='Source', sub='both fists', head='clean', output='both fists')
    base = run(c, yb, label='Base', sub='both feet', head='clean', flow_from=cell_x(SELECTED) + CELL_W, flow_color=CLEAN_DARK, phase=2.0)
    # the head's output is copied from the source trial into the base trial
    x = src['head_x']
    ym = (src['frame_y0'] + base['frame_y1']) / 2
    c.line([x, x], [src['head_y0'], base['head_y1'] + 0.07], color=CLEAN_DARK, lw=1.5, z=4, guard=True)
    c.head(x, base['head_y1'] + 0.005, color=CLEAN_DARK, direction='down', size=0.075)
    c.box(x - 0.075, ym - 0.075, x + 0.075, ym + 0.075, fc=CLEAN, ec=CLEAN_DARK, lw=1.2, r=0.02, z=5)
    c.text(x + 0.15, ym, 'copy this head\u2019s output', size=FS_SMALL + 0.5, ha='left', style='italic', color=CLEAN_DARK)
    # its effect: the base trial's prediction moves toward the source class
    prediction_scale(c, base['yc'], 0.65, 'transfer')
    # same-class control: the donor is a trial of the base trial's own class
    yk = 0.28
    c.line([0.12, W - 0.02], [0.52, 0.52], color=RULE, lw=0.8, z=0)
    c.text(X['label'], yk, 'Control', size=FS_ROW, ha='right', weight='bold')
    c.text(X['in0'], yk, 'copy from another both-feet trial instead: no transfer expected', ha='left', style='italic')
    prediction_scale(c, yk, 0.0, None)
    return c.save('fig_method_3_activation_patching')


if __name__ == '__main__':
    ok = [fig_ablation(), fig_tracing(), fig_patching()]
    print('all layouts ok' if all(ok) else 'layout problems reported above')
