"""Export all eight role means and paired-seed uncertainty for the manuscript."""
from pathlib import Path
import argparse
import pandas as pd
from qcotrust.stats import bootstrap_ci

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--paper',type=Path,required=True)
    args=parser.parse_args()
    data=pd.read_csv(ROOT/'results/reference_v2/seed_metrics.csv')
    data=data[data.suite=='roles']
    methods=[('trust_classical','000'),('qcot_a','100'),('qcot_i','010'),('qcot_t','001'),
             ('qcot_ai','110'),('qcot_at','101'),('qcot_it','011'),('qcot_ait','111')]
    rows=[r'\begin{table}[t]',
          r'\caption{\textbf{Complete $2^3$ role cube in the hard cell.} Adapter-specific mean net utility; the final column averages adapters within each of 30 seeds and reports the mean [pointwise 95\% seed-bootstrap interval]. A is analytical correlation, I is simulated pair stock, and T is classical certification/fallback/review.}',
          r'\label{tab:roles}',r'\centering\footnotesize',r'\renewcommand{\arraystretch}{1.16}',
          r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lcccc}',r'\toprule',
          r'Roles A/I/T & Global & Claim & Public & Mean [95\% interval] \\',r'\midrule']
    for method,role in methods:
        selected=data[data.method==method]
        values=selected.groupby('seed').net_utility.mean()
        low,high=bootstrap_ci(values.to_numpy(),f'camera_ready_complete_role|{method}')
        means=[selected[selected.adapter==a].net_utility.mean() for a in ['global_team','claim_verify','public_response']]
        rows.append(role+' & '+' & '.join(f'{x:.3f}' for x in means)+
                    f' & {values.mean():.3f} [{low:.3f}, {high:.3f}]'+r' \\')
    rows += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (args.paper/'tabs/role_cube.tex').write_text('\n'.join(rows)+'\n')


if __name__=='__main__':main()
