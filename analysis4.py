import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

df = pd.read_csv('World_Bank_Data_India.csv')
df = df.apply(lambda x: pd.to_numeric(x, errors='coerce'))

model_data = df[['Years', 'GDP_PP_EMP', 'EMP_SRV', 'INFL']].dropna()
Y = model_data['GDP_PP_EMP']
X = sm.add_constant(model_data[['EMP_SRV', 'INFL']])
model = sm.OLS(Y, X).fit()

historical_years = model_data['Years'].values
historical_srv = model_data['EMP_SRV'].values

slope, intercept = np.polyfit(historical_years, historical_srv, 1)

future_years = np.arange(2017, 2031)
baseline_future_srv = intercept + slope * future_years
optimistic_future_srv = baseline_future_srv + 3
pessimistic_future_srv = baseline_future_srv - 3

future_infl = 5.0

X_pred_baseline = np.column_stack([np.ones(len(baseline_future_srv)), baseline_future_srv, np.repeat(future_infl, len(baseline_future_srv))])
X_pred_optimistic = np.column_stack([np.ones(len(optimistic_future_srv)), optimistic_future_srv, np.repeat(future_infl, len(optimistic_future_srv))])
X_pred_pessimistic = np.column_stack([np.ones(len(pessimistic_future_srv)), pessimistic_future_srv, np.repeat(future_infl, len(pessimistic_future_srv))])

pred_baseline = model.predict(X_pred_baseline)
pred_optimistic = model.predict(X_pred_optimistic)
pred_pessimistic = model.predict(X_pred_pessimistic)

plt.style.use('seaborn-v0_8-darkgrid')

fig1, ax1 = plt.subplots(figsize=(13, 8))
fig1.patch.set_facecolor('white')

ax1.set_facecolor('#f8f9fa')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['left'].set_linewidth(1.5)
ax1.spines['bottom'].set_linewidth(1.5)
ax1.tick_params(labelsize=12)

ax1.plot(historical_years, historical_srv, color='#2c3e50', linewidth=4, label='Historical (1991-2016)', zorder=3)
ax1.plot(future_years, optimistic_future_srv, color='#27ae60', linestyle='--', linewidth=3.5, label='Optimistic Scenario', zorder=2)
ax1.plot(future_years, baseline_future_srv, color='#3498db', linestyle='--', linewidth=3.5, label='Baseline Scenario', zorder=2)
ax1.plot(future_years, pessimistic_future_srv, color='#e74c3c', linestyle='--', linewidth=3.5, label='Pessimistic Scenario', zorder=2)

ax1.axvline(x=2016.5, color='#95a5a6', linestyle=':', linewidth=2.5, alpha=0.7, zorder=1)
ax1.fill_betweenx([18, 50], 2016.5, 2030.5, color='#f39c12', alpha=0.1, zorder=0)
ax1.text(2022, 25, 'PREDICTION\nZONE', fontsize=13, color='#e67e22', fontweight='bold', 
		bbox=dict(boxstyle='round,pad=1', facecolor='#fff8dc', edgecolor='#e67e22', linewidth=2, alpha=0.9))

ax1.set_title('Job Shift Projections to 2030', fontsize=17, fontweight='bold', pad=20)
ax1.set_ylabel('% of Workforce in Services', fontsize=14, fontweight='bold')
ax1.set_xlabel('Year', fontsize=14, fontweight='bold')
ax1.legend(loc='upper left', fontsize=12, framealpha=0.97, edgecolor='#2c3e50', fancybox=True, shadow=True)
ax1.grid(linestyle='--', alpha=0.25)
ax1.set_ylim(18, 50)
ax1.margins(x=0.02)

plt.subplots_adjust(left=0.12, right=0.95, top=0.90, bottom=0.12)
plt.show()

fig2, ax2 = plt.subplots(figsize=(16, 9))
fig2.patch.set_facecolor('white')

ax2.set_facecolor('#f8f9fa')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_linewidth(1.5)
ax2.spines['bottom'].set_linewidth(1.5)
ax2.tick_params(labelsize=12)

ax2.plot(historical_years, Y, color='#2c3e50', linewidth=4, label='Historical Productivity (1991-2016)', zorder=3)
ax2.plot(future_years, pred_optimistic, color='#27ae60', linestyle='--', linewidth=3.5, marker='o', markersize=5, label='Optimistic Projection', zorder=2)
ax2.plot(future_years, pred_baseline, color='#3498db', linestyle='--', linewidth=3.5, marker='s', markersize=5, label='Baseline Projection', zorder=2)
ax2.plot(future_years, pred_pessimistic, color='#e74c3c', linestyle='--', linewidth=3.5, marker='^', markersize=5, label='Pessimistic Projection', zorder=2)

ax2.fill_between(future_years, pred_optimistic, pred_pessimistic, color='#e74c3c', alpha=0.08, zorder=0)

ax2.axvline(x=2016.5, color='#95a5a6', linestyle=':', linewidth=2.5, alpha=0.7, zorder=1)

final_baseline_value = pred_baseline[-1]
ax2.annotate(f'2030 Baseline\n${final_baseline_value:,.0f}', 
			xy=(2029.8, final_baseline_value), xytext=(2025, final_baseline_value + 3500),
			arrowprops=dict(arrowstyle='->', color='#3498db', lw=3, connectionstyle='arc3,rad=0.2'),
			fontsize=13, fontweight='bold', color='#2c3e50',
			bbox=dict(boxstyle='round,pad=1', facecolor='#e8f4f8', edgecolor='#3498db', lw=3, alpha=0.98))

ax2.set_title('Projected Worker Productivity to 2030', fontsize=17, fontweight='bold', pad=20)
ax2.set_ylabel('GDP per Person Employed ($)', fontsize=14, fontweight='bold')
ax2.set_xlabel('Year', fontsize=14, fontweight='bold')
ax2.legend(loc='lower right', fontsize=12, framealpha=0.97, edgecolor='#2c3e50', fancybox=True, shadow=True)
ax2.grid(linestyle='--', alpha=0.25)
ax2.margins(x=0.02, y=0.05)

plt.subplots_adjust(left=0.11, right=0.96, top=0.91, bottom=0.11)
plt.show()