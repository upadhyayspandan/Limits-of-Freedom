import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('World_Bank_Data_India.csv')
df = df.apply(lambda x: pd.to_numeric(x, errors='coerce'))

reg1_data = df[['GDP_PP_EMP', 'EMP_SRV', 'INFL']].dropna()
Y1 = reg1_data['GDP_PP_EMP']
X1 = sm.add_constant(reg1_data[['EMP_SRV', 'INFL']])
model1 = sm.OLS(Y1, X1).fit()

reg2_data = df[['FRTL', 'GDP_PP_EMP', 'EMP_SRV']].dropna()
Y2 = reg2_data['FRTL']
X2 = sm.add_constant(reg2_data[['GDP_PP_EMP', 'EMP_SRV']])
model2 = sm.OLS(Y2, X2).fit()

plt.style.use('seaborn-v0_8-darkgrid')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 8))
fig.patch.set_facecolor('white')

for ax in [ax1, ax2]:
	ax.set_facecolor('#f8f9fa')
	ax.spines['top'].set_visible(False)
	ax.spines['right'].set_visible(False)
	ax.tick_params(labelsize=11)

coefs1 = model1.params.drop('const')
ci1 = model1.conf_int().drop('const')
colors1 = ['#27ae60' if x > 0 else '#e74c3c' for x in coefs1.values]

ax1.barh(coefs1.index, coefs1.values, color=colors1, alpha=0.85, height=0.6, edgecolor='#2c3e50', linewidth=1.5)
ax1.errorbar(coefs1.values, coefs1.index, xerr=[coefs1.values - ci1[0], ci1[1] - coefs1.values], 
			 fmt='none', ecolor='#2c3e50', capsize=8, linewidth=2.5, alpha=0.8)
ax1.axvline(x=0, color='#34495e', linestyle='--', linewidth=2.5, alpha=0.7)
ax1.set_title('What Drives Worker Productivity?', fontsize=16, fontweight='bold', pad=20)
ax1.set_xlabel('Impact on Productivity ($)', fontsize=13, fontweight='bold')
ax1.set_ylabel('Variables', fontsize=13, fontweight='bold')
ax1.grid(axis='x', linestyle='--', alpha=0.3)

coefs2 = model2.params.drop('const')
ci2 = model2.conf_int().drop('const')
colors2 = ['#3498db' if x > 0 else '#e67e22' for x in coefs2.values]

ax2.barh(coefs2.index, coefs2.values, color=colors2, alpha=0.85, height=0.6, edgecolor='#2c3e50', linewidth=1.5)
ax2.errorbar(coefs2.values, coefs2.index, xerr=[coefs2.values - ci2[0], ci2[1] - coefs2.values], 
			 fmt='none', ecolor='#2c3e50', capsize=8, linewidth=2.5, alpha=0.8)
ax2.axvline(x=0, color='#34495e', linestyle='--', linewidth=2.5, alpha=0.7)
ax2.set_title('What Drives Fertility Drop?', fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Impact on Fertility Rate', fontsize=13, fontweight='bold')
ax2.set_ylabel('Variables', fontsize=13, fontweight='bold')
ax2.grid(axis='x', linestyle='--', alpha=0.3)

plt.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.12, wspace=0.4)
plt.show()

fig, (ax3, ax4) = plt.subplots(1, 2, figsize=(20, 7))
fig.patch.set_facecolor('white')

for ax in [ax3, ax4]:
	ax.set_facecolor('#f8f9fa')
	ax.spines['top'].set_visible(False)
	ax.spines['right'].set_visible(False)

predictions1 = model1.predict(X1)
ax3.scatter(Y1, predictions1, color='#3498db', s=120, alpha=0.7, edgecolors='#2c3e50', linewidth=1.5)
ax3.plot([Y1.min(), Y1.max()], [Y1.min(), Y1.max()], color='#e74c3c', linestyle='--', linewidth=3, label='Perfect Prediction', alpha=0.8)
ax3.set_title('Model 1: Actual vs. Predicted Productivity', fontsize=15, fontweight='bold', pad=15)
ax3.set_xlabel('Actual Reality ($)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Predicted Value ($)', fontsize=12, fontweight='bold')
ax3.legend(fontsize=11, framealpha=0.95)
ax3.grid(linestyle='--', alpha=0.4)

predictions2 = model2.predict(X2)
ax4.scatter(Y2, predictions2, color='#2ecc71', s=120, alpha=0.7, edgecolors='#2c3e50', linewidth=1.5)
ax4.plot([Y2.min(), Y2.max()], [Y2.min(), Y2.max()], color='#e74c3c', linestyle='--', linewidth=3, label='Perfect Prediction', alpha=0.8)
ax4.set_title('Model 2: Actual vs. Predicted Fertility', fontsize=15, fontweight='bold', pad=15)
ax4.set_xlabel('Actual Reality (Births/Woman)', fontsize=12, fontweight='bold')
ax4.set_ylabel('Predicted Value (Births/Woman)', fontsize=12, fontweight='bold')
ax4.legend(fontsize=11, framealpha=0.95)
ax4.grid(linestyle='--', alpha=0.4)

plt.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.1, wspace=0.3)
plt.show()