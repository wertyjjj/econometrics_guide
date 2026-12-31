import numpy as np, statsmodels.api as sm
rng = np.random.default_rng(1)
n = 200
X1 = rng.normal(size=n)
X2 = 0.6 * X1 + rng.normal(size=n)        # X1和X2相關
Y = 1 + 0.5 * X1 + 2.5 * X2 + rng.normal(size=n)

# 1. 用矩陣公式自己算 β̂＝(X′X)⁻¹X′Y
X = np.column_stack([np.ones(n), X1, X2])
b = np.linalg.inv(X.T @ X) @ X.T @ Y
e = Y - X @ b
mse = e @ e / (n - 3)
se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * mse)
print('自己算的β̂：', b.round(3))
print('自己算的SE：', se.round(3))
print('statsmodels：', sm.OLS(Y, X).fit().params.round(3))

# 2. 偏迴歸係數＝先濾掉X2的影響（FWL定理）
rY = sm.OLS(Y, sm.add_constant(X2)).fit().resid
rX1 = sm.OLS(X1, sm.add_constant(X2)).fit().resid
print('殘差對殘差的斜率：', round(sm.OLS(rY, rX1).fit().params[0], 3))

# 3. 簡單迴歸斜率＝偏迴歸係數＋β̂2×δ̂
simple = sm.OLS(Y, sm.add_constant(X1)).fit().params[1]
delta = sm.OLS(X2, sm.add_constant(X1)).fit().params[1]
print('簡單迴歸斜率：', round(simple, 3), '　公式：', round(b[1] + b[2] * delta, 3))
