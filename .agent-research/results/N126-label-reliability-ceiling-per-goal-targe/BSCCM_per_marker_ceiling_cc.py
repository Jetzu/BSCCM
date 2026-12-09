# Origin: cc (2026-12-09, N126; after the coordinator relayed the user's GOAL re-base to min-over-8-single-markers >= .80)
# Purpose: per single marker ceiling (mean of b10/b01) from BSCCM_ceiling_table_cc.csv and whether .80 is reachable on the current labels
import os, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); C = pd.read_csv(H + '/BSCCM_ceiling_table_cc.csv')
C = C[C.target.str.startswith('single:')]
cols = ['r_pooled', 'r_within_fov', 'r_max', 'r_max_null_nodetrend', 'r_max_null_split2', 'r_max_delta_method', 'r_E14_vs_null']
w = C.pivot_table(index='target', columns='direction', values=cols)
out = pd.DataFrame({'E14_b10': w[('r_pooled', 'b10')], 'E14_b01': w[('r_pooled', 'b01')], 'E14_mean': C.groupby('target').r_pooled.mean(),
                    'rmax_b10': w[('r_max', 'b10')], 'rmax_b01': w[('r_max', 'b01')], 'rmax_mean_primary': C.groupby('target').r_max.mean(),
                    'rmax_mean_nodetrend': C.groupby('target').r_max_null_nodetrend.mean(), 'rmax_mean_delta': C.groupby('target').r_max_delta_method.mean(),
                    'E14_within_fov_mean': C.groupby('target').r_within_fov.mean(), 'r_E14_vs_null_mean': C.groupby('target').r_E14_vs_null.mean()})
out['reach_80_primary'] = out.rmax_mean_primary >= .80; out['reach_80_conservative'] = out[['rmax_mean_nodetrend', 'rmax_mean_delta']].min(1) >= .80
out = out.sort_values('rmax_mean_primary'); out.to_csv(H + '/BSCCM_per_marker_ceiling_cc.csv'); print(out.round(3).to_string())
print('min over 8: primary', round(out.rmax_mean_primary.min(), 3), 'conservative', round(out[['rmax_mean_nodetrend', 'rmax_mean_delta']].min(1).min(), 3))
