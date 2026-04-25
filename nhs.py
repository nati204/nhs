# NHS Hospital Admissions Diverging Heatmap
# COMP4037 Coursework 2

# Research Question: Which categories of hospital admissions were impacted
# the most and least by the 2020-21 COVID-19 lockdown, compared to their
# long-term trend from 2010-11 to 2023-24?


import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from openpyxl import load_workbook
import warnings
warnings.filterwarnings('ignore')

FOLDER = r"NHS Hospital Admissions"

ALL_FILES = {
    "2010-11": ("hosp-epis-stat-admi-prim-2010-11-diag-sum.xls",        "xls"),
    "2011-12": ("hosp-epis-stat-admi-diag-2011-12-prim-diag-sum.xls",  "xls"),
    "2012-13": ("hosp-epis-stat-admi-diag-2012-13-tab.xlsx",        "xlsx"),
    "2013-14": ("hosp-epis-stat-admi-diag-2013-14-tab.xlsx",        "xlsx"),
    "2014-15": ("hosp-epis-stat-admi-diag-2014-15-tab.xlsx",        "xlsx"),
    "2015-16": ("hosp-epis-stat-admi-diag-2015-16-tab.xlsx",        "xlsx"),
    "2016-17": ("hosp-epis-stat-admi-diag-2016-17-tab.xlsx",        "xlsx"),
    "2017-18": ("hosp-epis-stat-admi-diag-2017-18-tab.xlsx",        "xlsx"),
    "2018-19": ("hosp-epis-stat-admi-diag-2018-19-tab.xlsx",        "xlsx"),
    "2019-20": ("hosp-epis-stat-admi-diag-2019-20-tab supp.xlsx",   "xlsx"),
    "2020-21": ("hosp-epis-stat-admi-diag-2020-21-tab.xlsx",        "xlsx"),
    "2021-22": ("hosp-epis-stat-admi-diag-2021-22-tab.xlsx",        "xlsx"),
    "2022-23": ("hosp-epis-stat-admi-diag-2022-23-tab_V2.xlsx",     "xlsx"),
    "2023-24": ("hosp-epis-stat-admi-diag-2023-24-tab.xlsx",        "xlsx"),
}

# ICD-10 chapter mapping based on first letter of diagnosis code
ICD_CHAPTERS = {
    'A': 'Infectious & Parasitic Diseases',
    'B': 'Infectious & Parasitic Diseases',
    'C': 'Neoplasms (Cancer)',
    'D': 'Blood & Immune Disorders',
    'E': 'Endocrine & Metabolic',
    'F': 'Mental & Behavioral',
    'G': 'Nervous System',
    'H': 'Eye & Ear',
    'I': 'Circulatory System',
    'J': 'Respiratory System',
    'K': 'Digestive System',
    'L': 'Skin & Subcutaneous',
    'M': 'Musculoskeletal',
    'N': 'Genitourinary System',
    'O': 'Pregnancy & Childbirth',
    'P': 'Perinatal Conditions',
    'Q': 'Congenital Malformations',
    'R': 'Symptoms & Signs',
    'S': 'Injury & Poisoning',
    'T': 'Injury & Poisoning',
    'U': 'Special Codes (COVID-19)',
    'Z': 'Factors Influencing Health',
}


def get_summary_sheet_name(wb):
    for name in wb.sheetnames:
        if 'summary' in name.lower():
            return name
    return None


def load_year(year, path, fmt):
    if fmt == "xls":
        # 2010-11 is an older .xls format, data starts at row 15
        df = pd.read_excel(path, engine="xlrd", header=15)
        df = df.dropna(how='all')
        code_col = df.columns[0]
        df['code'] = df[code_col].str.extract(r'^([A-Z]\d{2}(?:-[A-Z]?\d+)?)')
        result = pd.DataFrame({
            'code':       df['code'],
            'admissions': pd.to_numeric(df['Admissions'], errors='coerce'),
        })
    else:
        wb = load_workbook(path, read_only=True)
        sheet_name = get_summary_sheet_name(wb)
        all_rows = list(wb[sheet_name].iter_rows(values_only=True))
        wb.close()

        # Header row position is not consistent across years so scan for it
        header_row_idx = None
        for i, row in enumerate(all_rows):
            if row[0] and 'Primary diagnosis' in str(row[0]) and 'code' in str(row[0]).lower():
                header_row_idx = i
                break

        df = pd.read_excel(path, sheet_name=sheet_name, header=header_row_idx)
        df = df.dropna(how='all')
        df['code'] = df[df.columns[0]].astype(str).str.strip()

        # The admissions column name changed in later years
        adm_col = next((c for c in df.columns if 'admission' in str(c).lower()
                        and 'episode' not in str(c).lower()), None)
        if adm_col is None:
            adm_col = next((c for c in df.columns if 'admission' in str(c).lower()), None)

        result = pd.DataFrame({
            'code':       df['code'],
            'admissions': pd.to_numeric(df[adm_col], errors='coerce') if adm_col else np.nan,
        })

    result['year'] = year
    result = result[result['code'].notna()]
    result = result[~result['code'].isin(['nan', 'Total', '', 'NaN'])]
    result = result[result['code'].str.match(r'^[A-Z]\d', na=False)]
    result['chapter'] = result['code'].str[0].map(ICD_CHAPTERS)
    return result


print("Loading data...")
all_dfs = []
for year, (filename, fmt) in ALL_FILES.items():
    path = os.path.join(FOLDER, filename)
    if not os.path.exists(path):
        print(f"  WARNING: could not find file for {year}")
        continue
    df = load_year(year, path, fmt)
    all_dfs.append(df)
    print(f"  {year}: {len(df)} rows loaded")

combined = pd.concat(all_dfs, ignore_index=True)
print(f"\nTotal: {len(combined)} rows across {combined['year'].nunique()} years\n")

chapter_year = combined.groupby(['year', 'chapter']).agg(
    admissions=('admissions', 'sum')
).reset_index()

# Remove COVID-19 special codes since they have no pre-pandemic baseline
chapter_year = chapter_year[chapter_year['chapter'] != 'Special Codes (COVID-19)']

years = list(ALL_FILES.keys())
pivot_adm = chapter_year.pivot(index='chapter', columns='year', values='admissions')
pivot_adm = pivot_adm.reindex(columns=years)

# Calculate % change from 2010-11 baseline so all chapters are comparable
# regardless of their absolute admission volumes
baseline = '2010-11'
pivot_pct = pivot_adm.copy().astype(float)
for col in pivot_adm.columns:
    pivot_pct[col] = ((pivot_adm[col] - pivot_adm[baseline]) / pivot_adm[baseline]) * 100
pivot_pct[baseline] = 0.0
pivot_pct = pivot_pct.dropna(how='all')

lockdown = '2020-21'
pivot_pct = pivot_pct.loc[pivot_pct[lockdown].fillna(0).sort_values().index]

chapters = pivot_pct.index.tolist()
n_rows = len(chapters)
n_cols = len(years)
z = pivot_pct.values

print("Building heatmap...")

cmap = LinearSegmentedColormap.from_list('nhs_div', [
    '#1a4e8a', '#5c9fd6', '#c7dff2', '#f8f5f0',
    '#f5cfc7', '#d95f44', '#8b1a0a'
], N=512)

# Cap colour scale at +-80% so the Pregnancy & Childbirth outlier
# (+1465%) doesn't compress the range for every other category
norm = TwoSlopeNorm(vmin=-80, vcenter=0, vmax=80)

fig, ax = plt.subplots(figsize=(17, 9))
fig.patch.set_facecolor('#faf8f4')
ax.set_facecolor('#faf8f4')

for i in range(n_rows):
    for j in range(n_cols):
        val = z[i, j]
        color = '#e0ddd8' if np.isnan(val) else cmap(norm(np.clip(val, -80, 80)))
        ax.add_patch(plt.Rectangle([j, i], 1, 1, color=color))

        if np.isnan(val):
            txt, fc, fs = 'N/A', '#aaaaaa', 7.5
        elif years[j] == baseline:
            txt, fc, fs = 'Base', '#888888', 7.5
        else:
            sign = '+' if val > 0 else ''
            txt = f'{sign}{val:.0f}%'
            fc  = '#ffffff' if abs(np.clip(val, -80, 80)) > 45 else '#1a1a1a'
            fs  = 8.5 if abs(val) < 100 else 7.5
        ax.text(j + 0.5, i + 0.5, txt, ha='center', va='center',
                fontsize=fs, color=fc, fontfamily='DejaVu Sans')

# Grid lines between cells
for j in range(1, n_cols):
    ax.axvline(j, color='#faf8f4', linewidth=0.8, zorder=3)
for i in range(1, n_rows):
    ax.axhline(i, color='#faf8f4', linewidth=0.8, zorder=3)

ax.set_xlim(0, n_cols)
ax.set_ylim(0, n_rows)
ax.set_xticks([j + 0.5 for j in range(n_cols)])
ax.set_xticklabels(years, rotation=40, ha='right', fontsize=9, color='#333')
ax.set_yticks([i + 0.5 for i in range(n_rows)])
ax.set_yticklabels(chapters, fontsize=9.5, color='#1a1a1a')
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, orientation='vertical',
                    fraction=0.018, pad=0.02, aspect=28)
cbar.set_ticks([-80, -60, -40, -20, 0, 20, 40, 60, 80])
cbar.set_ticklabels(['<=-80%', '-60%', '-40%', '-20%', '0%',
                     '+20%', '+40%', '+60%', '>=+80%'])
cbar.ax.tick_params(labelsize=8.5, colors='#333')
cbar.set_label('% Change from\n2010-11 Baseline', fontsize=9,
               color='#333', labelpad=8)
cbar.outline.set_visible(False)

fig.text(0.5, 0.97,
    'NHS Hospital Admissions: % Change from 2010-11 Baseline by ICD-10 Chapter',
    ha='center', va='top', fontsize=13.5, fontweight='bold', color='#1a1a1a')
ax.set_xlabel('Financial Year', fontsize=10, color='#333', labelpad=8)
ax.set_ylabel('ICD-10 Diagnosis Chapter', fontsize=10, color='#333', labelpad=10)
fig.text(0.01, 0.01,
   'Data: NHS Digital, Hospital Episode Statistics (HES), Admitted Patient Care. '
   'Rows sorted by 2020-21 lockdown impact (largest decrease at bottom).',
   ha='left', va='bottom', fontsize=7.5, color='#777', style='italic')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])

output_png = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nhs_heatmap.png')
plt.savefig(output_png, dpi=180, bbox_inches='tight',
            facecolor='#faf8f4', edgecolor='none')
print(f"\nDone! Image saved to: {output_png}")