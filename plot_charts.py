import csv
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from collections import defaultdict, Counter

# ── Load data ────────────────────────────────────────────────────────────────
rows = []
with open('results.csv') as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)

complete = [r for r in rows if r['review_status'] == 'complete']

def flt(v):
    try: return float(v)
    except: return None

STRATA  = ['oral', 'spotlight', 'poster', 'reject']
COLORS  = {
    'oral':      '#378ADD',
    'spotlight': '#1D9E75',
    'poster':    '#BA7517',
    'reject':    '#D85A30',
}

# ── Compute mean scores by stratum ───────────────────────────────────────────
or_means, api_means, ns = [], [], []
for s in STRATA:
    srows    = [r for r in complete if r['stratum'] == s]
    or_vals  = [flt(r['or_rating_raw'])   for r in srows if flt(r['or_rating_raw'])]
    api_vals = [flt(r['api_rating_norm']) for r in srows if flt(r['api_rating_norm'])]
    or_means.append(sum(or_vals)  / len(or_vals)  if or_vals  else 0)
    api_means.append(sum(api_vals) / len(api_vals) if api_vals else 0)
    ns.append(len(srows))

# ── Compute score distributions ──────────────────────────────────────────────
or_vals_all  = [flt(r['or_rating_raw'])   for r in complete if flt(r['or_rating_raw'])]
api_vals_all = [flt(r['api_rating_norm']) for r in complete if flt(r['api_rating_norm'])]

# Bin API scores into the ICLR buckets: 1,3,5,6,8,10
def bin_score(v):
    if v <= 2:   return 1
    if v <= 4:   return 3
    if v <= 5.4: return 5
    if v <= 7:   return 6
    if v <= 9:   return 8
    return 10

api_binned = [bin_score(v) for v in api_vals_all]
score_labels = [1, 3, 5, 6, 8, 10]

or_counts  = Counter(or_vals_all)
api_counts = Counter(api_binned)
or_dist  = [or_counts.get(s, 0)  for s in score_labels]
api_dist = [api_counts.get(s, 0) for s in score_labels]

# ── Plot ──────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 6))
fig.patch.set_facecolor('#0f0f0f')
gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

# ── Chart 1: Mean score by stratum ───────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_facecolor('#1a1a1a')
for spine in ax1.spines.values():
    spine.set_color('#333')

x = np.arange(len(STRATA))
w = 0.35

bars_api = ax1.bar(x - w/2, api_means, w,
                   color=[COLORS[s] for s in STRATA], alpha=0.9,
                   label='Real (API)', zorder=3)
bars_or  = ax1.bar(x + w/2, or_means, w,
                   color=[COLORS[s] for s in STRATA], alpha=0.4,
                   label='OpenReviewer', zorder=3, hatch='//')

# Value labels
for bar, val in zip(bars_api, api_means):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.1,
             f'{val:.2f}', ha='center', va='bottom', color='#ccc', fontsize=8.5)
for bar, val, n in zip(bars_or, or_means, ns):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.1,
             f'{val:.2f}', ha='center', va='bottom', color='#999', fontsize=8.5)

# n= labels below x axis
for i, (s, n) in enumerate(zip(STRATA, ns)):
    ax1.text(i, -0.6, f'n={n}', ha='center', color='#666', fontsize=7.5)

ax1.set_xticks(x)
ax1.set_xticklabels(STRATA, color='#aaa', fontsize=10)
ax1.set_ylabel('Mean rating (1–10 scale)', color='#888', fontsize=9)
ax1.set_title('Mean score by stratum', color='#ddd', fontsize=12, pad=8)
ax1.tick_params(colors='#666', labelsize=8)
ax1.grid(axis='y', color='#2a2a2a', linewidth=0.5)
ax1.set_ylim(0, 10.5)
ax1.legend(fontsize=9, framealpha=0, labelcolor='#aaa', loc='upper right')

# ── Chart 2: Score distributions ─────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor('#1a1a1a')
for spine in ax2.spines.values():
    spine.set_color('#333')

x2 = np.arange(len(score_labels))
w2 = 0.35

bars_api2 = ax2.bar(x2 - w2/2, api_dist, w2,
                    color='#378ADD', alpha=0.85, label='Real (API)', zorder=3)
bars_or2  = ax2.bar(x2 + w2/2, or_dist, w2,
                    color='#D85A30', alpha=0.85, label='OpenReviewer', zorder=3)

for bar, val in zip(bars_api2, api_dist):
    if val > 0:
        ax2.text(bar.get_x() + bar.get_width()/2, val + 0.5,
                 str(val), ha='center', va='bottom', color='#ccc', fontsize=8.5)
for bar, val in zip(bars_or2, or_dist):
    if val > 0:
        ax2.text(bar.get_x() + bar.get_width()/2, val + 0.5,
                 str(val), ha='center', va='bottom', color='#ccc', fontsize=8.5)

score_labels_str = ['1\nstrong reject', '3\nreject', '5\nmarginal–', '6\nmarginal+', '8\naccept', '10\nstrong accept']
ax2.set_xticks(x2)
ax2.set_xticklabels(score_labels_str, color='#aaa', fontsize=8)
ax2.set_ylabel('Number of papers', color='#888', fontsize=9)
ax2.set_title('Score distributions', color='#ddd', fontsize=12, pad=8)
ax2.tick_params(colors='#666', labelsize=8)
ax2.grid(axis='y', color='#2a2a2a', linewidth=0.5)
ax2.legend(fontsize=9, framealpha=0, labelcolor='#aaa', loc='upper left')
ax2.set_ylim(0, 75)

fig.suptitle('OpenReviewer vs Real Reviewer Scores  ·  n=116 complete papers',
             color='#ddd', fontsize=12, y=1.02)

plt.savefig('charts.png', dpi=150, bbox_inches='tight', facecolor='#0f0f0f')
print("Saved charts.png")

