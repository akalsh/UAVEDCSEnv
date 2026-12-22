"""Plot a fixed instance, not a case selected by outcome."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uav_pilot import digest
from uavedcs import generate_plane


def plot(folder, seed, case):
    record = json.loads((folder / f'{seed}.json').read_text())
    data = generate_plane(**record['data'])
    assert record['data_sha256'] == digest(data)
    xy = data['locs'][case].numpy() / 1000
    first = data['plugs'].size(1) + 1
    needs = np.array(record['direct_margin_wh'][case]) < 0
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.6), layout='constrained')
    fig.suptitle(f'Planar pickup  /  {seed} · case {case:03d}      60 requests · 10 UAVs · 4 single-plug sites',
                 fontsize=16, fontweight='bold', color='#182d46')
    for ax in axes:
        ax.set(xlim=(-2.95, 2.95), ylim=(-2.95, 2.95), aspect='equal', xlabel='East (km)')
        ax.set_axisbelow(True)
        ax.grid(color='#dae1e8', linewidth=.7)
        ax.set_facecolor('#f7f9fc')
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.scatter(*xy[1], marker='s', s=115, c='#10243f', edgecolors='white', zorder=6)
        ax.scatter(*xy[2:first].T, marker='P', s=180, c='#0e9975', edgecolors='white', zorder=6)
    axes[0].set_ylabel('North (km)')
    axes[0].scatter(*xy[first:][~needs].T, c='#416a93', s=24, edgecolors='white', linewidth=.6, label='Direct trip possible')
    axes[0].scatter(*xy[first:][needs].T, c='#cd3b39', marker='D', s=38, edgecolors='white', linewidth=.6,
                    label='Station required')
    axes[0].set_title(f'Fleet reachability\n{needs.sum()} requests require a public site', fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.extend([Line2D([], [], marker=m, markersize=9, linestyle='', color=c) for m, c in
                    [('s', '#10243f'), ('P', '#0e9975')]])
    axes[0].legend(handles, labels + ['Base', 'Public site'], loc='upper center', bbox_to_anchor=(.5, -.12),
                   ncol=2, frameon=False, fontsize=9)
    with np.load(folder / f'{seed}.npz') as traces:
        for ax, key, title in zip(axes[1:], ('M_one_one', 'M_ten_one'),
                                   ('Queue-aware planning', 'Planning as if plugs were unlimited')):
            rows = record['results'][key]
            for i, actions in enumerate(traces[key][case].T):
                route = np.r_[1, actions[actions > 0].astype(int)]
                col = plt.get_cmap('tab10')(i)
                ax.plot(*xy[route].T, color=col, lw=1.15, alpha=.78)
                ax.scatter(*xy[route[route >= first]].T, s=23, c=[col], edgecolors='white', linewidth=.55, zorder=4)
            ax.set_title(f"{title}\nDelivery {rows['delivery_s'][case]:.0f} s  ·  Queue {rows['queue_s'][case]:.0f} UAV-s",
                         fontsize=12)
            ax.text(.5, -.16, 'Each color = one UAV  ·  all sorties shown', ha='center', transform=ax.transAxes,
                    fontsize=9, color='#41546c')
    dest = folder / f'plane_{seed}_{case}.png'
    with dest.open('xb') as f:
        fig.savefig(f, format='png', dpi=125)
    plt.close(fig)
    print(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--case', type=int, default=0)
    args = parser.parse_args()
    plot(args.folder, args.seed, args.case)
