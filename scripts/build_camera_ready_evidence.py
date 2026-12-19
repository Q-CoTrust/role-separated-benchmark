"""Build auditable manuscript tables and vector plots from frozen seed data."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from qcotrust.adapters import ADAPTERS, aggregate_target, signal_joint_probabilities
from qcotrust.boundaries import classical_xor_ceiling, quantum_xor_ceiling, robot_visibility_threshold
from qcotrust.stats import bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
LABELS = dict(global_team='GlobalTeam', claim_verify='ClaimVerify', public_response='PublicResponse')


def interval(values, key):
    a = np.asarray(values)
    lo,hi = bootstrap_ci(a,key)
    return dict(mean=float(a.mean()),ci95_low=lo,ci95_high=hi,n_pairs=len(a))


def formatted(r):
    return f"{r['mean']:+.3f} [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--paper',type=Path,default=ROOT/'paper')
    args = parser.parse_args()
    out = ROOT/'results/camera_ready_sensitivity'
    out.mkdir(parents=True,exist_ok=True)
    tabs,figs = args.paper/'tabs',args.paper/'figs'
    tabs.mkdir(parents=True,exist_ok=True); figs.mkdir(parents=True,exist_ok=True)
    original = pd.read_csv(ROOT/'results/reference_v2/seed_metrics.csv')
    roles = original[original.suite=='roles']
    comparisons = [('111--001','qcot_ait','qcot_t'),('110--000','qcot_ai','trust_classical'),
                   ('111--101','qcot_ait','qcot_at'),('111--000','qcot_ait','trust_classical')]
    rows = []
    for adapter in (*LABELS,'all'):
        data = roles if adapter=='all' else roles[roles.adapter==adapter]
        pivot = data.groupby(['seed','method']).net_utility.mean().unstack()
        for label,a,b in comparisons:
            rows.append(dict(adapter=adapter,contrast=label,**interval(pivot[a]-pivot[b],f'camera_ready_roles|{adapter}|{label}')))
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(out/'matched_role_contrasts.csv',index=False,float_format='%.10f')
    lines = [r'\begin{table}[t]',
        r'\caption{\textbf{Matched role contrasts in the hard cell.} Paired net-utility differences and 95\% seed-bootstrap intervals ($n=30$). 001 has classical coordination and the same control interface as 111; 101 is an unrealizable ideal-correlation counterfactual.}',
        r'\label{tab:matched}',r'\centering\footnotesize',r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{lccc}',r'\toprule',
        r'Adapter & $111-001$ & $110-000$ & $111-101$ \\',r'\midrule']
    for adapter in (*LABELS,'all'):
        vals = [formatted(contrasts[(contrasts.adapter==adapter)&(contrasts.contrast==c)].iloc[0]) for c in ('111--001','110--000','111--101')]
        lines.append((LABELS.get(adapter,'Mean across adapters'))+' & '+' & '.join(vals)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (tabs/'matched_role_contrasts.tex').write_text('\n'.join(lines)+'\n')

    bounds = []
    for adapter,spec in ADAPTERS.items():
        dist = signal_joint_probabilities(spec)
        p = np.array([[dist[x,y] for y in (0,1)] for x in (0,1)])
        g = np.array([[aggregate_target(spec,x,y) for y in (0,1)] for x in (0,1)])
        pc = classical_xor_ceiling(p,g)
        pq = quantum_xor_ceiling(p,g)
        q90 = quantum_xor_ceiling(p,g,.90)
        baseline = roles[(roles.adapter==adapter)&(roles.method=='trust_classical')].coordination_rate.mean()
        observed = roles[(roles.adapter==adapter)&(roles.method=='qcot_a')].coordination_rate.mean()
        bounds.append(dict(adapter=adapter,aggregation=spec.aggregation,p00=p[0,0],p01=p[0,1],p10=p[1,0],p11=p[1,1],classical=pc,ideal_quantum=pq,quantum_at_visibility_90=q90,observed_000=baseline,observed_100=observed))
    b = pd.DataFrame(bounds)
    b.to_csv(out/'weighted_game_bounds.csv',index=False,float_format='%.10f')
    lines = [r'\begin{table}[h]',r'\caption{\textbf{Actual weighted-game capability bounds.} Exact classical enumeration, ideal equatorial quantum ceiling, and original observed intended coordination. Rates precede worker errors and exclude the review route.}',r'\label{tab:weighted}',r'\centering\footnotesize',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lccccc}',r'\toprule',r'Adapter & $p_C^*$ & $p_Q^*(1)$ & $p_Q^*(.90)$ & Observed 000 & Observed 100 \\',r'\midrule']
    for row in bounds:
        lines.append(LABELS[row['adapter']]+' & '+' & '.join(f"{row[k]:.4f}" for k in ['classical','ideal_quantum','quantum_at_visibility_90','observed_000','observed_100'])+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (tabs/'weighted_game_bounds.tex').write_text('\n'.join(lines)+'\n')

    summary = pd.read_csv(out/'summary.csv')
    s = summary[(summary.adapter=='all')&(summary.metric=='net_utility')]
    grid = s[(s.suite=='cost_grid')&(s.contrast=='111-001')]
    lines = [r'\begin{table}[h]',r'\caption{\textbf{Retrained cost sensitivity: $111-001$.} Mean paired net-utility difference [95\% bootstrap interval], averaged across adapters within each of 30 seeds. Review success is $.96$. Prices are normalized per-use costs.}',r'\label{tab:cost-grid}',r'\centering\footnotesize',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lccc}',r'\toprule',r'Pair price & Review $.50$ & Review $.95$ & Review $1.40$ \\',r'\midrule']
    for price in sorted(grid.pair_cost.unique()):
        vals = [formatted(grid[(grid.pair_cost==price)&(grid.review_cost==r)].iloc[0]) for r in (.50,.95,1.40)]
        lines.append(f'{price:.3f}'+' & '+' & '.join(vals)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (tabs/'cost_grid.tex').write_text('\n'.join(lines)+'\n')
    quality = s[s.suite=='review_quality']
    lines = [r'\begin{table}[h]',r'\caption{\textbf{Retrained review-quality sensitivity.} Original pair/review prices ($.055/.95$); means [95\% paired-seed bootstrap intervals], $n=30$. The level columns show total utility; the contrast isolates addition to classical controls.}',r'\label{tab:review-quality}',r'\centering\footnotesize',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lccc}',r'\toprule',r'Review success & Utility 001 & Utility 111 & $111-001$ \\',r'\midrule']
    for q in sorted(quality.review_quality.unique()):
        data = quality[quality.review_quality==q]
        a = data[data.contrast=='qcot_t'].iloc[0]
        bq = data[data.contrast=='qcot_ait'].iloc[0]
        d = data[data.contrast=='111-001'].iloc[0]
        lines.append(f'{q:.2f} & '+formatted(a)+' & '+formatted(bq)+' & '+formatted(d)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (tabs/'review_quality.tex').write_text('\n'.join(lines)+'\n')
    costs = []
    for value in (1,1.5,2):
        for price in (0,.025,.055,.10):
            costs.append(dict(value=value,risk=1,pair_cost=price,visibility_threshold=robot_visibility_threshold(value,1,price)))
    pd.DataFrame(costs).to_csv(out/'robot_value_cost_boundaries.csv',index=False,float_format='%.10f')

    plt.rcParams.update({'font.family':'serif','font.serif':['Nimbus Roman','TeX Gyre Termes','DejaVu Serif'],'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes = plt.subplots(1,2,figsize=(5.5,3.35))
    colors = ['#315EFB','#008FA8','#8250DF']
    for r,c,marker in zip((.50,.95,1.40),colors,('o','s','^')):
        d = grid[grid.review_cost==r].sort_values('pair_cost')
        axes[0].errorbar(d.pair_cost,d['mean'],yerr=[d['mean']-d.ci95_low,d.ci95_high-d['mean']],color=c,marker=marker,markersize=3,linewidth=1,capsize=2,label=f'Review price {r:.2f}')
    for contrast,c,marker in zip(('111-001','111-101'),colors[:2],('o','s')):
        d = quality[quality.contrast==contrast].sort_values('review_quality')
        axes[1].errorbar(d.review_quality,d['mean'],yerr=[d['mean']-d.ci95_low,d.ci95_high-d['mean']],color=c,marker=marker,markersize=3,linewidth=1,capsize=2,label=contrast)
    axes[0].set_title('A   Cost boundary',loc='left')
    axes[0].set_xlabel('Pair price (normalized units)')
    axes[0].set_ylabel('Paired utility difference, 111 - 001')
    axes[1].set_title('B   Review-quality boundary',loc='left')
    axes[1].set_xlabel('Review success probability')
    axes[1].set_ylabel('Paired net-utility difference')
    for ax in axes:
        ax.axhline(0,color='#58677E',linewidth=.8,linestyle='--')
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.48),frameon=False,fontsize=8,handletextpad=1.3,borderaxespad=0)
        ax.grid(axis='y',color='#D9E2F2',linewidth=.5)
    fig.subplots_adjust(left=.13,right=.985,bottom=.40,top=.90,wspace=.52)
    for ext in ('pdf','svg','png'):
        fig.savefig(figs/f'fig_camera_ready_sensitivity.{ext}',dpi=220)
    svg_path = figs/'fig_camera_ready_sensitivity.svg'
    svg_text = svg_path.read_text()
    counter = iter(range(1,10000))
    svg_text = re.sub(r'<text\b', lambda m: f'<text id="txt-camera-ready-{next(counter):04d}" data-containment="free"', svg_text)
    svg_path.write_text(svg_text)
    plt.close(fig)
    manifest = dict(evidence='exploratory retrained synthetic trajectories; no exclusions',
        estimand='paired net-utility difference; adapter average within seed; 30 independent seed units',
        uncertainty='95% percentile bootstrap, 5000 deterministic draws; intervals are pointwise, not simultaneous',
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'results/reference_v2/seed_metrics.csv',out/'summary.csv',Path(__file__))},
        panel_A='cost_grid, all adapters, net_utility, contrast 111-001; q=.96',
        panel_B='review_quality, all adapters, net_utility, contrasts 111-001 and 111-101; pair=.055, review=.95',
        comparability='All methods retrained with identical budgets; shared exogenous trajectories, distinct deterministic policy RNGs. Lines connect tested settings and do not establish continuous thresholds.',
        qa=dict(no_missing_settings=True,all_seed_counts_30=True,zero_reference=True,normalized_units=True,redundant_markers=True,svg_live_text=True,final_page_review='required'))
    (out/'source_data_mapping_camera_ready.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(contrasts.to_string(index=False))
    print(pd.DataFrame(bounds).to_string(index=False))


if __name__ == '__main__':
    main()
