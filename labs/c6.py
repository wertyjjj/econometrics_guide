import numpy as np, statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
rng = np.random.default_rng(6)
T, rho = 200, 0.7
x = np.cumsum(rng.normal(size=T)) * 0.3 + rng.normal(size=T)
eps = rng.normal(size=T)
u = np.zeros(T)
for t in range(1, T):
    u[t] = rho * u[t - 1] + eps[t]          # AR(1)誤差
y = 1 + 2 * x + u
X = sm.add_constant(x)

ols = sm.OLS(y, X).fit()
print(f'DW＝{durbin_watson(ols.resid):.3f}，約等於2(1−ρ̂)')
print('OLS：', ols.params.round(3), ' SE', ols.bse.round(3))
# Cochrane-Orcutt：反覆估ρ再做準差分
co = sm.GLSAR(y, X, rho=1).iterative_fit(maxiter=20)
print(f'估計的ρ̂＝{co.model.rho[0]:.3f}')
print('GLS：', co.params.round(3), ' SE', co.bse.round(3))
print('Newey-West SE：', ols.get_robustcov_results('HAC', maxlags=4).bse.round(3))
