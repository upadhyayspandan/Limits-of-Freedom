
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('World_Bank_Data_India.csv')
df = df.apply(lambda x: pd.to_numeric(x, errors='coerce'))

plt.style.use('seaborn-v0_8-darkgrid')
fig, axes = plt.subplots(1, 3, figsize=(22, 7))
fig.patch.set_facecolor('white')

for ax in axes:
	ax.set_facecolor('#f8f9fa')
	ax.spines['top'].set_visible(False)
	ax.spines['right'].set_visible(False)

years = df['Years']

axes[0].plot(years, df['POP_014'] / 1e6, color='#3498db', linewidth=3.5, label='Kids (0-14)')
axes[0].plot(years, df['POP_1564'] / 1e6, color='#2ecc71', linewidth=3.5, label='Working Age (15-64)')
axes[0].plot(years, df['POP_65'] / 1e6, color='#e74c3c', linewidth=3.5, label='Elderly (65+)')
axes[0].set_title('The Demographic Dividend', fontsize=16, fontweight='bold', pad=20)
axes[0].set_xlabel('Year', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Population (Millions)', fontsize=12, fontweight='bold')
axes[0].legend(loc='best', fontsize=11, framealpha=0.95)
axes[0].grid(True, linestyle='--', alpha=0.4)

axes[1].plot(years, df['EMP_AGR'], color='#27ae60', linewidth=3.5, label='Agriculture (%)')
axes[1].plot(years, df['EMP_SRV'], color='#f39c12', linewidth=3.5, label='Services (%)')
axes[1].plot(years, df['EMP_IND'], color='#95a5a6', linewidth=3.5, label='Industry (%)')
axes[1].set_title('The Great Migration of Jobs', fontsize=16, fontweight='bold', pad=20)
axes[1].set_xlabel('Year', fontsize=12, fontweight='bold')
axes[1].set_ylabel('% of Total Employment', fontsize=12, fontweight='bold')
axes[1].legend(loc='best', fontsize=11, framealpha=0.95)
axes[1].grid(True, linestyle='--', alpha=0.4)

axes[2].plot(years, df['D_COM'], color='#9b59b6', linewidth=3.5, marker='o', markersize=6, label='Communicable (Infections)')
axes[2].plot(years, df['D_NC'], color='#c0392b', linewidth=3.5, marker='s', markersize=6, label='Non-Communicable (Lifestyle)')
axes[2].set_title('How India Dies', fontsize=16, fontweight='bold', pad=20)
axes[2].set_xlabel('Year', fontsize=12, fontweight='bold')
axes[2].set_ylabel('% of Total Deaths', fontsize=12, fontweight='bold')
axes[2].legend(loc='best', fontsize=11, framealpha=0.95)
axes[2].grid(True, linestyle='--', alpha=0.4)

plt.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.1, wspace=0.3)
plt.show()
