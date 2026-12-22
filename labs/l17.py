import numpy as np, pandas as pd
import statsmodels.api as sm
rng = np.random.default_rng(7)
days = np.arange(-250, 11)                     # 相對事件日
rm = rng.normal(0.0004, 0.01, len(days))       # 市場報酬
r = 0.0002 + 1.2 * rm + rng.normal(0, 0.008, len(days))
r[days == 0] += 0.03                           # 事件日真的多了3%
df = pd.DataFrame({'day': days, 'r': r, 'rm': rm})

est = df[(df.day >= -250) & (df.day <= -30)]   # 估計期
mm = sm.OLS(est.r, sm.add_constant(est.rm)).fit()
a, b = mm.params; sd = mm.resid.std()
win = df[(df.day >= -1) & (df.day <= 1)].copy()
win['AR'] = win.r - (a + b * win.rm)
car = win.AR.sum(); t = car / (sd * np.sqrt(len(win)))
print(f'α={a:.5f}  β={b:.3f}')
print(win[['day', 'AR']].round(4).to_string(index=False))
print(f'CAR[-1,+1]={car:.4f}  t={t:.2f}')
print(f"只看事件日AR的t={win.AR[win.day == 0].iloc[0] / sd:.2f}")
