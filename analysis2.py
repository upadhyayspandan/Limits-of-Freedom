import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('World_Bank_Data_India.csv')
df = df.apply(lambda x: pd.to_numeric(x, errors='coerce'))

plt.style.use('seaborn-v0_8-darkgrid')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 7))
fig.patch.set_facecolor('white')

for ax in [ax1, ax2]:
	ax.set_facecolor('#f8f9fa')
	ax.spines['top'].set_visible(False)
	ax.spines['right'].set_visible(False)

years = df['Years']

ax1.plot(years, df['EMP_AGR'], label='% of Workers in Agriculture', color='#27ae60', linewidth=3.5)
ax1.plot(years, df['GDP_AGR'], label='% of GDP from Agriculture', color='#f39c12', linestyle='--', linewidth=3.5)
ax1.fill_between(years, df['EMP_AGR'], df['GDP_AGR'], color='#e74c3c', alpha=0.18, label='Inefficiency Gap')

ax1.set_title('Paradox 1: The Farming Trap', fontsize=16, fontweight='bold', pad=20)
ax1.set_xlabel('Year', fontsize=12, fontweight='bold')
ax1.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
ax1.legend(loc='upper right', fontsize=11, framealpha=0.95)
ax1.grid(True, linestyle='--', alpha=0.4)

edu_df = df[['Years', 'LF_ADVN_EDU', 'UEM_ADVN_EDU']].dropna()
x = range(len(edu_df))
width = 0.38

ax2.bar([i - width/2 for i in x], edu_df['LF_ADVN_EDU'], width, label='Highly Educated in Labor Force (%)', color='#3498db', alpha=0.85, edgecolor='#2980b9', linewidth=1.5)
ax2.bar([i + width/2 for i in x], edu_df['UEM_ADVN_EDU'], width, label='Unemployment Among Educated (%)', color='#e74c3c', alpha=0.85, edgecolor='#c0392b', linewidth=1.5)

ax2.set_xticks(x)
ax2.set_xticklabels(edu_df['Years'].astype(int), fontsize=11)
ax2.set_title('Paradox 2: The Education Illusion', fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Year', fontsize=12, fontweight='bold')
ax2.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
ax2.legend(fontsize=11, framealpha=0.95)
ax2.grid(True, linestyle='--', alpha=0.4, axis='y')

plt.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.1, wspace=0.35)
plt.show()