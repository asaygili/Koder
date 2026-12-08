"""Duyarlılık analizleri — Makale 1 ana NB modelinin sağlamlığı.
S1 en aktif 10 / 50 kullanıcıyı çıkar · S2 şikayet yerine saatlik tekil kullanıcı sayısı
S3 aktif kullanıcı ofseti (katılım düşüşü) · S4 sabah 06–09 saatlerini çıkar · S5 yıl yıl
S6 gecikmeli etkiler (0–2, 3–5, 6–11, 12–23 saat) · S7 artık otokorelasyonu · S8 K–KD yön payı
Çıktı: cikti/duyarlilik.csv, cikti/duyarlilik.json, fig/9_duyarlilik.png
"""
import json, os, numpy as np, pandas as pd, warnings
import matplotlib, matplotlib.ticker; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import statsmodels.api as sm, statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
H = os.path.dirname(os.path.abspath(__file__)); plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})

m = pd.read_excel(f'{H}/veri/User ID Masking Data.xlsx', header=1)
m['dt'] = pd.to_datetime(m.Date.astype(str) + ' ' + m.Time.astype(str), dayfirst=True)
e = json.load(open(f'{H}/era5_corlu.json', encoding='utf-8'))['hourly']
w = pd.DataFrame(e); w['t'] = pd.to_datetime(w.pop('time')); w = w.set_index('t')
w.columns = ['T', 'RH', 'WS', 'WD', 'P', 'BLH', 'PR', 'CC']
w = w.loc[m.dt.min().floor('D'):m.dt.max().ceil('D')]
for c in ['T', 'RH', 'WS', 'BLH']: w[c + '3'] = w[c].rolling(3, 1).mean()
u, v = -w.WS * np.sin(np.radians(w.WD)), -w.WS * np.cos(np.radians(w.WD))
w['WD3'] = (np.degrees(np.arctan2(-u.rolling(3, 1).mean(), -v.rolling(3, 1).mean())) + 360) % 360
w['lBLH3'] = np.log(w.BLH3.clip(lower=10)); w['sWD'], w['cWD'] = np.sin(np.radians(w.WD3)), np.cos(np.radians(w.WD3))
w['hour'], w['dow'], w['month'], w['year'] = w.index.hour, w.index.dayofweek, w.index.month, w.index.year
for k in (1, 2): w[f's{k}'], w[f'c{k}'] = np.sin(2 * np.pi * k * w.hour / 24), np.cos(2 * np.pi * k * w.hour / 24)
# gecikmeli pencere ortalamaları (S6)
for c, src in [('lB', np.log(w.BLH.clip(lower=10))), ('W', w.WS)]:
    w[f'{c}_0_2'] = src.rolling(3, 1).mean()
    w[f'{c}_3_5'] = src.shift(3).rolling(3, 1).mean()
    w[f'{c}_6_11'] = src.shift(6).rolling(6, 1).mean()
    w[f'{c}_12_23'] = src.shift(12).rolling(12, 1).mean()
IQR = {'lBLH3': w.lBLH3.quantile(.75) - w.lBLH3.quantile(.25), 'WS3': w.WS3.quantile(.75) - w.WS3.quantile(.25)}
F = 'n ~ C(dow) + C(month) + C(year) + lBLH3 + WS3 + T3 + RH3 + sWD + cWD + s1 + c1 + s2 + c2'

def series(mm, unique=False):
    g = mm.assign(h=mm.dt.dt.floor('h')).groupby('h')
    s = (g.Username.nunique() if unique else g.size()).reindex(w.index, fill_value=0)
    return w.assign(n=s.values)

def fit(d, f=F, offset=None, terms=('lBLH3', 'WS3')):
    d = d.dropna(subset=['lBLH3', 'WS3', 'T3', 'RH3'] + [t for t in terms if t in d.columns])
    po = smf.glm(f, data=d, family=sm.families.Poisson(), offset=offset if offset is None else offset.loc[d.index]).fit()
    mu, y = po.mu, d.n.values; a = float(sm.OLS(((y - mu) ** 2 - y) / mu, mu).fit().params[0])
    r = smf.glm(f, data=d, family=sm.families.NegativeBinomial(alpha=max(a, 1e-3)),
                offset=offset if offset is None else offset.loc[d.index]).fit(cov_type='cluster', cov_kwds={'groups': d.index.normalize().factorize()[0]})
    ci = r.conf_int(); out = {'alpha': round(a, 2), 'n_sikayet': int(d.n.sum())}
    for t in terms:
        s = IQR.get(t, 1.0)
        out[t] = (np.exp(r.params[t] * s), np.exp(ci.loc[t, 0] * s), np.exp(ci.loc[t, 1] * s), r.pvalues[t])
    return out, r

rows = []
def add(name, res):
    o, _ = res
    for t in ('lBLH3', 'WS3'):
        rows.append({'senaryo': name, 'degisken': 'BLH (log)' if t == 'lBLH3' else 'Rüzgâr', 'IRR': o[t][0], 'alt': o[t][1], 'ust': o[t][2], 'p': o[t][3],
                     'n_sikayet': o['n_sikayet'], 'alpha': o['alpha']})

base = series(m); add('Ana model', fit(base))
top = m.Username.value_counts()
add('En aktif 10 kullanıcı çıkarıldı', fit(series(m[~m.Username.isin(top.index[:10])])))
add('En aktif 50 kullanıcı çıkarıldı', fit(series(m[~m.Username.isin(top.index[:50])])))
add('Tekil kullanıcı sayısı (saatlik)', fit(series(m, unique=True)))
# S3: önceki 30 gündeki aktif kullanıcı sayısı ofseti
daily_users = m.assign(d=m.dt.dt.normalize()).groupby('d').Username.apply(set)
idx = pd.date_range(w.index.min().normalize(), w.index.max().normalize())
act = pd.Series([len(set().union(*daily_users.reindex(pd.date_range(dd - pd.Timedelta(days=30), dd - pd.Timedelta(days=1))).dropna()))
                 if len(daily_users.reindex(pd.date_range(dd - pd.Timedelta(days=30), dd - pd.Timedelta(days=1))).dropna()) else 0 for dd in idx], index=idx)
off = np.log(act.reindex(base.index.normalize()).values + 1); off = pd.Series(off, index=base.index)
add('Aktif kullanıcı ofseti (30 gün)', fit(base, offset=off))
add('Sabah 06–09 hariç', fit(base[~base.hour.between(6, 9)]))
for y in [2021, 2022, 2023]:
    add(f'Yalnız {y}', fit(base[base.year == y], f=F.replace(' + C(year)', '')))
add('Yalnız 2024–2025', fit(base[base.year >= 2024]))
T = pd.DataFrame(rows); T[['IRR', 'alt', 'ust']] = T[['IRR', 'alt', 'ust']].round(3); T['p'] = T.p.map(lambda x: float(f'{x:.2g}'))
T.to_csv(f'{H}/cikti/duyarlilik.csv', index=False)
OUT = {'senaryolar': T.to_dict('records')}

# S6: gecikmeli etkiler (pencere başına, 1 birim: log-BLH için IQR, rüzgâr için IQR)
FL = 'n ~ C(dow) + C(month) + C(year) + T3 + RH3 + sWD + cWD + s1 + c1 + s2 + c2 + ' + ' + '.join(
    f'{c}_{l}' for c in ['lB', 'W'] for l in ['0_2', '3_5', '6_11', '12_23'])
IQR.update({f'lB_{l}': IQR['lBLH3'] for l in ['0_2', '3_5', '6_11', '12_23']}); IQR.update({f'W_{l}': IQR['WS3'] for l in ['0_2', '3_5', '6_11', '12_23']})
lo, rlag = fit(base, f=FL, terms=[f'{c}_{l}' for c in ['lB', 'W'] for l in ['0_2', '3_5', '6_11', '12_23']])
OUT['gecikme'] = {k: [round(float(x), 3) for x in v[:3]] + [float(f'{v[3]:.2g}')] for k, v in lo.items() if k not in ('alpha', 'n_sikayet')}

# S7: ana modelin artık otokorelasyonu + gecikmeli bağımlı değişkenle yeniden uyum
_, r0 = fit(base); res = pd.Series(r0.resid_pearson, index=base.dropna(subset=['lBLH3']).index)
OUT['artik_ACF'] = {f'lag{k}': round(float(res.autocorr(k)), 3) for k in (1, 2, 3, 24)}
b2 = base.assign(ln1=np.log1p(base.n.shift(1)), ln2=np.log1p(base.n.shift(2))).dropna(subset=['ln1', 'ln2'])
o_ar, r_ar = fit(b2, f=F + ' + ln1 + ln2')
OUT['AR_model'] = {t: [round(float(x), 3) for x in o_ar[t][:3]] + [float(f'{o_ar[t][3]:.2g}')] for t in ('lBLH3', 'WS3')}
rows2 = [{'senaryo': 'Gecikmeli bağımlı değişken (AR2)', 'degisken': 'BLH (log)' if t == 'lBLH3' else 'Rüzgâr', 'IRR': o_ar[t][0], 'alt': o_ar[t][1], 'ust': o_ar[t][2]} for t in ('lBLH3', 'WS3')]
T = pd.concat([T, pd.DataFrame(rows2).round(3)], ignore_index=True); T.to_csv(f'{H}/cikti/duyarlilik.csv', index=False)

# S8: K–KD (0–56°) yönünden gelen rüzgâr altında yapılan şikayet payı / iklimsel pay
def nne_ratio(mm):
    x = mm.join(w[['WD3', 'WS3']], on=mm.dt.dt.floor('h')).dropna(subset=['WD3']); x = x[x.WS3 >= 1]
    clim = ((w.WD3 < 56.25) & (w.WS3 >= 1)).sum() / (w.WS3 >= 1).sum()
    return round(float((x.WD3 < 56.25).mean() / clim), 3), len(x)
OUT['KKD_yon_orani'] = {'tumu': nne_ratio(m), 'top10_haric': nne_ratio(m[~m.Username.isin(top.index[:10])]),
                        'top50_haric': nne_ratio(m[~m.Username.isin(top.index[:50])]),
                        'tek_bildirimli_kullanicilar': nne_ratio(m[m.Username.isin(top.index[top == 1])])}

# ---- şekil ----
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
order = T.senaryo.drop_duplicates().tolist()
for ax, var in zip(axs, ['BLH (log)', 'Rüzgâr']):
    s = T[T.degisken == var].set_index('senaryo').reindex(order)
    yy = np.arange(len(s))[::-1]
    ax.errorbar(s.IRR, yy, xerr=[s.IRR - s.alt, s.ust - s.IRR], fmt='o', c='C3', capsize=2)
    ax.axvline(1, c='k', lw=.8); ax.axvline(s.IRR.iloc[0], c='C3', ls=':', lw=.8)
    ax.set_yticks(yy); ax.set_yticklabels(order); ax.set_xscale('log'); ax.set_xticks([.3, .4, .5, .6, .8, 1, 1.2]); ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.1f')); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_title(f'{var}: IQR başına oran çarpanı')
fig.suptitle('Duyarlılık analizleri (NB, gün kümelenmiş %95 GA)'); fig.tight_layout(); fig.savefig(f'{H}/fig/9_duyarlilik.png'); plt.close()

json.dump(OUT, open(f'{H}/cikti/duyarlilik.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
pd.set_option('display.width', 200); print(T.to_string(index=False))
print(json.dumps({k: v for k, v in OUT.items() if k != 'senaryolar'}, ensure_ascii=False, indent=1))
