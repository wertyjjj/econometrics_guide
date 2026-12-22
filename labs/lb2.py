import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
rng = np.random.default_rng(4)
# 100個「策略」，全部沒有真實預測力：每個120個月的報酬平均都是0
rets = rng.normal(0, 4, size=(100, 120))
t, p = stats.ttest_1samp(rets, 0, axis=1)
print('不校正、p<0.05的策略數：', (p < 0.05).sum())
for method in ['bonferroni', 'holm', 'fdr_bh']:
    rej = multipletests(p, alpha=0.05, method=method)[0]
    print(f'{method:10s} 仍顯著：{rej.sum()}')
print('樣本內最好的t值：', round(t.max(), 2))
