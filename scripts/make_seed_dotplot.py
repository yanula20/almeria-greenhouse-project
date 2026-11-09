"""Figure 4.1: test IoU of all 35 runs (7 models x 5 seeds).

One row per model, ordered by mean test IoU. Each dot is one seed; color and
marker give the input the model sees at test time. The black tick is the
five-seed mean and the black line spans the mean +/- one standard deviation.
Dashed lines mark the two reference models: the satellite U-Net (the floor a
satellite-only method must beat) and the aerial U-Net.
"""
import statistics as st, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# test IoU per seed, seeds 42, 1, 2, 3, 4 (outputs/seed_sweep.json, 4 dp)
# mean and std as reported in Table 4.1 (computed from full-precision scores)
REPORTED = {'DINOv2 partial fine-tune': (0.8828, 0.0017), 'Aerial U-Net': (0.8778, 0.0084),
            'DINOv2 probe': (0.8697, 0.0002), 'Naive fusion U-Net': (0.8623, 0.0156),
            'Satellite U-Net': (0.8480, 0.0073), 'Prithvi partial fine-tune': (0.8296, 0.0034),
            'Prithvi probe': (0.8183, 0.0005)}
runs = [  # (label, input group, scores) -- best first
 ('DINOv2 partial fine-tune',  'aerial', [0.8808,0.8815,0.8838,0.8849,0.8831]),
 ('Aerial U-Net',              'aerial', [0.8739,0.8827,0.8648,0.8827,0.8851]),
 ('DINOv2 probe',              'aerial', [0.8696,0.8697,0.8695,0.8700,0.8699]),
 ('Naive fusion U-Net',        'both',   [0.8350,0.8672,0.8680,0.8671,0.8742]),
 ('Satellite U-Net',           's2',     [0.8530,0.8533,0.8485,0.8355,0.8494]),
 ('Prithvi partial fine-tune', 's2',     [0.8326,0.8295,0.8239,0.8312,0.8310]),
 ('Prithvi probe',             's2',     [0.8191,0.8178,0.8184,0.8178,0.8182]),
]
# validated categorical slots 1-3 (all-pairs CVD-safe); marker shape repeats the encoding
STYLE = {'aerial': ('#2a78d6', 'o', 'Aerial'),
         'both':   ('#eb6834', 'D', 'Aerial + Sentinel-2'),
         's2':     ('#1baf7a', 's', 'Sentinel-2')}
INK, MUTED, GRID = '#1a1a1a', '#6b6b6b', '#e4e4e4'

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],  # Times-like, to match the thesis
                     'mathtext.fontset': 'stix', 'font.size': 9, 'axes.edgecolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': INK})
fig, ax = plt.subplots(figsize=(6.3, 3.6))
n = len(runs)
jit = [-0.18, -0.09, 0.0, 0.09, 0.18]      # vertical offsets so tied scores stay visible

# reference lines: satellite U-Net mean (floor) and aerial U-Net mean
for name, txt in [('Satellite U-Net', 'satellite U-Net mean'), ('Aerial U-Net', 'aerial U-Net mean')]:
    m = REPORTED[name][0]
    ax.axvline(m, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(m, n - 0.38, f'{txt}\n{m:.3f}', ha='center', va='bottom', fontsize=7, color=MUTED,
            bbox=dict(facecolor='white', edgecolor='none', pad=1.0), zorder=2)

for i, (name, grp, v) in enumerate(runs):
    y = n - 1 - i
    col, mk, _ = STYLE[grp]
    m, s = REPORTED[name]
    ax.hlines(y, m - s, m + s, color=INK, lw=1.3, zorder=3)                 # mean +/- std
    ax.scatter(v, [y + j for j in jit], s=26, marker=mk, color=col,
               edgecolor='white', linewidth=0.7, zorder=4)                  # one dot per seed
    ax.vlines(m, y - 0.30, y + 0.30, color=INK, lw=1.8, zorder=5)           # mean
    ax.text(0.8915, y, f'{m:.4f} ± {s:.4f}', va='center', ha='left', fontsize=7.5,
            color=INK)

# thin separators between the three input groups
for y in (n - 3.5, n - 4.5):
    ax.axhline(y, color=GRID, lw=0.8, zorder=0)

ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in runs][::-1])
ax.set_xlim(0.812, 0.891); ax.set_ylim(-0.6, n + 0.45)
ax.set_xticks([0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89])
ax.set_xlabel('Test IoU', color=INK)
ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
for side in ('top', 'right', 'left'): ax.spines[side].set_visible(False)
ax.tick_params(axis='y', length=0)
ax.text(1.0, 1.0, 'Mean ± std', transform=ax.transAxes, ha='left', va='bottom',
        fontsize=7.5, color=MUTED)

handles = [Line2D([], [], marker=STYLE[k][1], ls='', color=STYLE[k][0], markeredgecolor='white',
                  markersize=6, label=STYLE[k][2]) for k in ('aerial', 'both', 's2')]
handles += [Line2D([], [], color=INK, lw=1.3, marker='|', markersize=9, mew=1.8, label='Mean ± 1 std')]
ax.legend(handles=handles, title='Input at test time:', title_fontsize=7.5, fontsize=7.5,
          loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False,
          alignment='left', handletextpad=0.3, columnspacing=1.2)
fig.tight_layout()
fig.savefig(sys.argv[1]); fig.savefig(sys.argv[1].replace('.pdf', '.png'), dpi=200)
