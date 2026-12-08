"""ERA5 doğrulaması: Çorlu Havalimanı (MGM 17054 / LTBU) saatlik METAR–SYNOP gözlemleri (NOAA ISD).
Çalıştırma: python -X utf8 dogrulama.py   (İngilizce şekil: python -X utf8 fig_en.py dogrulama.py)
Girdi : veri/mgm_ltbu/lt_YYYY.csv, era5_corlu.json, veri/User ID Masking Data.xlsx
Çıktı : fig/17_ERA5_istasyon.png, cikti/dogrulama.json
"""
import json, os, glob, numpy as np, pandas as pd, warnings
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import statsmodels.api as sm, statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
H = os.path.dirname(os.path.abspath(__file__)); OUT = {}
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150, 'axes.spines.top': False, 'axes.spines.right': False})

# ---- istasyon ----
s = pd.concat([pd.read_csv(f, usecols=['DATE', 'REPORT_TYPE', 'WND', 'TMP', 'DEW'], dtype=str) for f in sorted(glob.glob(f'{H}/veri/mgm_ltbu/lt_*.csv'))])
s['t'] = pd.to_datetime(s.DATE) + pd.Timedelta(hours=3)                       # UTC -> yerel (TRT, UTC+3)
w5 = s.WND.str.split(',', expand=True)
ws = pd.to_numeric(w5[3], errors='coerce').where(lambda x: x < 9999) / 10
ok = w5[4].isin(list('01459ACIMPRU'))
s['WS'] = ws.where(ok)
s['WD'] = pd.to_numeric(w5[0], errors='coerce').where(lambda x: x <= 360)
s.loc[w5[2] == 'C', ['WS']] = 0.0                                              # sakin
num = lambda c: pd.to_numeric(c.str.split(',').str[0], errors='coerce').where(lambda x: x.abs() < 999) / 10
s['T'], s['Td'] = num(s.TMP), num(s.DEW)
mag = lambda x: np.exp(17.625 * x / (243.04 + x))
s['RH'] = (100 * mag(s.Td) / mag(s['T'])).clip(upper=100)
s['u'], s['v'] = -s.WS * np.sin(np.radians(s.WD)), -s.WS * np.cos(np.radians(s.WD))
st = s.set_index('t')[['WS', 'T', 'RH', 'u', 'v']].resample('h').mean()
st['WD'] = (np.degrees(np.arctan2(-st.u, -st.v)) + 360) % 360

# ---- ERA5 (modellerde kullanılan hücre) ----
e = json.load(open(f'{H}/era5_corlu.json', encoding='utf-8'))['hourly']
w = pd.DataFrame(e); w['t'] = pd.to_datetime(w.pop('time')); w = w.set_index('t')
w.columns = ['T', 'RH', 'WS', 'WD', 'P', 'BLH', 'PR', 'CC']
J = w[['WS', 'WD', 'T', 'RH', 'BLH']].join(st[['WS', 'WD', 'T', 'RH']], rsuffix='_st').dropna(subset=['WS_st', 'T_st'])
J['hour'] = J.index.hour; night = (J.hour >= 21) | (J.hour <= 6)
OUT['n_saat'] = len(J); OUT['donem'] = [str(J.index.min()), str(J.index.max())]

def met(a, b):
    m = a.notna() & b.notna(); a, b = a[m], b[m]
    return {'ERA5_ort': round(a.mean(), 2), 'ist_ort': round(b.mean(), 2), 'yanlilik': round((a - b).mean(), 2),
            'RMSE': round(float(np.sqrt(((a - b) ** 2).mean())), 2), 'r': round(float(np.corrcoef(a, b)[0, 1]), 3), 'n': int(m.sum())}
for c in ['WS', 'T', 'RH']:
    OUT[c] = {'tum': met(J[c], J[c + '_st']), 'gece': met(J[c][night], J[c + '_st'][night])}
# saatlik değerler gün içi döngüyü taşır; gece ortalamalarının günden güne uyumu
N = J[night].groupby(J[night].index.normalize() - pd.to_timedelta((J[night].hour <= 6).astype(int), 'D')).mean()
OUT['gece_ort_gunluk_r'] = {c: round(float(N[c].corr(N[c + '_st'])), 3) for c in ['WS', 'T', 'RH']}
# yön: 8 dilim uyumu (her iki seride WS >= 1 m/s)
m = (J.WS >= 1) & (J.WS_st >= 1) & J.WD_st.notna()
dd = ((J.WD - J.WD_st + 180) % 360 - 180).abs()[m]
OUT['yon_fark_medyan'] = round(float(dd.median()), 1); OUT['yon_45_ici'] = round(float((dd <= 45).mean()), 3)
nne = lambda x: ((x >= 337.5) | (x < 67.5))                                     # K–KD (K, KKD, KD dilimleri)
OUT['K_KD_payi'] = {'ERA5': round(float(nne(J.WD[m]).mean()), 3), 'istasyon': round(float(nne(J.WD_st[m]).mean()), 3)}
OUT['sakin_gece_payi'] = {'ERA5': round(float((J.WS[night] < 1).mean()), 3), 'istasyon': round(float((J.WS_st[night] < 1).mean()), 3)}

# ---- şikayetler ve duyarlılık modelleri ----
mm = pd.read_excel(f'{H}/veri/User ID Masking Data.xlsx', header=1)
mm['dt'] = pd.to_datetime(mm.Date.astype(str) + ' ' + mm.Time.astype(str), dayfirst=True)
w = w.loc[mm.dt.min().floor('D'):mm.dt.max().ceil('D')]
d = w.join(st[['WS', 'T', 'RH', 'u', 'v']], rsuffix='_st').join(mm.set_index('dt').resample('h').size().rename('n')).fillna({'n': 0})
for c in ['T', 'RH', 'WS', 'BLH', 'T_st', 'RH_st', 'WS_st']: d[c + '3'] = d[c].rolling(3, min_periods=1).mean()
for suf, (uu, vv) in {'': (-d.WS * np.sin(np.radians(d.WD)), -d.WS * np.cos(np.radians(d.WD))), '_st': (d.u, d.v)}.items():
    a = np.arctan2(-uu.rolling(3, 1).mean(), -vv.rolling(3, 1).mean()); d['sWD' + suf], d['cWD' + suf] = np.sin(a), np.cos(a)
d['hour'], d['dow'], d['month'], d['year'] = d.index.hour, d.index.dayofweek, d.index.month, d.index.year
for k in (1, 2): d[f's{k}'], d[f'c{k}'] = np.sin(2 * np.pi * k * d.hour / 24), np.cos(2 * np.pi * k * d.hour / 24)
d['lBLH3'] = np.log(d.BLH3.clip(lower=10))
D = d.dropna(subset=['lBLH3', 'WS3', 'T3', 'RH3', 'WS_st3', 'T_st3', 'RH_st3', 'sWD_st'])
OUT['model_n_saat'] = len(D); OUT['model_n_sikayet'] = int(D.n.sum())
base = 'n ~ C(dow) + C(month) + C(year) + s1 + c1 + s2 + c2 + lBLH3'
F = {'ERA5': base + ' + WS3 + T3 + RH3 + sWD + cWD', 'istasyon': base + ' + WS_st3 + T_st3 + RH_st3 + sWD_st + cWD_st'}
po = smf.glm(F['ERA5'], data=D, family=sm.families.Poisson()).fit()
alpha = float(sm.OLS(((D.n - po.mu) ** 2 - D.n) / po.mu, po.mu).fit().params.iloc[0]); OUT['alpha'] = round(alpha, 3)
g = D.index.normalize().factorize()[0]; iq = lambda c: D[c].quantile(.75) - D[c].quantile(.25)
IRR = {}
for k, f in F.items():
    r = smf.glm(f, data=D, family=sm.families.NegativeBinomial(alpha=alpha)).fit(cov_type='cluster', cov_kwds={'groups': g})
    wsv = 'WS3' if k == 'ERA5' else 'WS_st3'
    IRR[k] = {'AIC': round(float(r.aic), 1)}
    for lab, v in [('BLH', 'lBLH3'), ('WS', wsv), ('T', wsv.replace('WS', 'T')), ('RH', wsv.replace('WS', 'RH'))]:
        b, ci, q = r.params[v], r.conf_int().loc[v], iq(v)
        IRR[k][lab] = [round(float(np.exp(b * q)), 3), round(float(np.exp(ci[0] * q)), 3), round(float(np.exp(ci[1] * q)), 3), float(f'{r.pvalues[v]:.2g}')]
OUT['NB_IRR_IQR'] = IRR
# şikayet saatlerinde K–KD fazlası (istasyon rüzgârı)
h = D[(D.WS_st >= 1)]; a = np.degrees(np.arctan2(-h.u, -h.v)) % 360
OUT['K_KD_fazlasi_istasyon'] = round(float(np.average(nne(a), weights=h.n) / nne(a).mean()), 3)
# gece epizot lojistiği (istasyon gece rüzgârı)
nt = d[(d.hour >= 21) | (d.hour <= 6)]
key = nt.index.normalize() - pd.to_timedelta((nt.hour <= 6).astype(int), 'D')
G = nt.groupby(key).agg(WSn=('WS_st', 'mean'), RHn=('RH_st', 'mean'), BLHn=('BLH', 'mean'))
Dy = d.resample('D').agg({'n': 'sum', 'T_st': 'max'}).join(G); Dy['E15'] = (Dy.n >= 15).astype(int)
Dy['month'], Dy['year'], Dy['lBLH'] = Dy.index.month, Dy.index.year, np.log(Dy.BLHn.clip(lower=10))
lg = smf.logit('E15 ~ lBLH + WSn + T_st + RHn + C(month) + C(year)', data=Dy.dropna()).fit(disp=0, maxiter=200)
OUT['logit_OR_gece_ruzgar_istasyon'] = [round(float(np.exp(lg.params.WSn)), 3), *[round(float(np.exp(x)), 3) for x in lg.conf_int().loc['WSn']], float(f'{lg.pvalues.WSn:.2g}')]
lg2 = smf.logit('E15 ~ WSn + T_st + RHn + C(month) + C(year)', data=Dy.dropna()).fit(disp=0, maxiter=200)
OUT['logit_OR_gece_ruzgar_istasyon_BLHsiz'] = [round(float(np.exp(lg2.params.WSn)), 3), float(f'{lg2.pvalues.WSn:.2g}')]
S = Dy.dropna(); S = S[S.month.between(7, 10)]
OUT['TemEki_gece_ruzgar_istasyon_medyan'] = [round(S.WSn[S.E15 == 1].median(), 2), round(S.WSn[S.E15 == 0].median(), 2),
                                             float(f"{__import__('scipy.stats', fromlist=['x']).mannwhitneyu(S.WSn[S.E15 == 1], S.WSn[S.E15 == 0]).pvalue:.2g}")]
# gece havalanma katsayısı, istasyon rüzgârıyla: karesel log-VC
Dy['lVC'] = np.log((nt.BLH * nt.WS_st).groupby(key).mean().clip(lower=1))
lv = smf.logit('E15 ~ lVC + I(lVC**2) + C(month) + C(year)', data=Dy.dropna()).fit(disp=0, maxiter=300)
b1, b2 = lv.params['lVC'], lv.params['I(lVC ** 2)']
OUT['VC_istasyon_karesel'] = {'b1': round(float(b1), 3), 'b2': round(float(b2), 3), 'p_b2': float(f"{lv.pvalues['I(lVC ** 2)']:.2g}"), 'tepe_m2s': round(float(np.exp(-b1 / (2 * b2))))}

# ---- şekil ----
fig, ax = plt.subplots(2, 2, figsize=(9, 7))
a0 = ax[0, 0]; hb = a0.hexbin(J.WS_st, J.WS, gridsize=35, bins='log', cmap='Blues', extent=(0, 12, 0, 12))
a0.plot([0, 12], [0, 12], 'k--', lw=.8); a0.set_xlabel('İstasyon rüzgâr hızı (m/s)'); a0.set_ylabel('ERA5 rüzgâr hızı (m/s)')
a0.set_title(f"(a) Saatlik rüzgâr hızı (r = {OUT['WS']['tum']['r']:.2f})")
a1 = ax[0, 1]; P = J.groupby('hour')[['WS', 'WS_st']].median()
a1.plot(P.index, P.WS, 'C0-o', ms=3, label='ERA5'); a1.plot(P.index, P.WS_st, 'C3-s', ms=3, label='Çorlu Havalimanı (MGM 17054)')
a1.set_xlabel('Saat (yerel)'); a1.set_ylabel('Medyan rüzgâr hızı (m/s)'); a1.set_xticks(range(0, 24, 3)); a1.legend(frameon=False, loc='upper left'); a1.set_title('(b) Gün içi rüzgâr döngüsü')
a2 = ax[1, 0]; sec = lambda x: ((x + 11.25) % 360 // 22.5).astype(int)
lbl = ['K', 'KKD', 'KD', 'DKD', 'D', 'DGD', 'GD', 'GGD', 'G', 'GGB', 'GB', 'BGB', 'B', 'BKB', 'KB', 'KKB']
fe, fs = [sec(x).value_counts(normalize=True).reindex(range(16), fill_value=0) * 100 for x in (J.WD[m], J.WD_st[m])]
x = np.arange(16); a2.bar(x - .2, fe, .4, color='C0', label='ERA5'); a2.bar(x + .2, fs, .4, color='C3', label='İstasyon')
a2.set_xticks(x); a2.set_xticklabels(lbl, fontsize=7, rotation=90); a2.set_ylabel('Sıklık (%)'); a2.legend(frameon=False); a2.set_title('(c) Rüzgâr yönü dağılımı (≥1 m/s)')
a3 = ax[1, 1]; labs = [('BLH', 'Sınır tabaka yüksekliği (log)'), ('WS', 'Rüzgâr hızı'), ('T', 'Sıcaklık'), ('RH', 'Bağıl nem')]
for j, (k, c) in enumerate([('ERA5', 'C0'), ('istasyon', 'C3')]):
    for i, (v, _) in enumerate(labs):
        e_, lo, hi, _p = IRR[k][v]; a3.errorbar(e_, i + (.15 if j else -.15), xerr=[[e_ - lo], [hi - e_]], fmt='o' if j else 's', color=c,
                                                 label=('ERA5 meteorolojisi' if not j else 'İstasyon meteorolojisi') if i == 0 else None)
a3.axvline(1, color='k', lw=.7); a3.set_yticks(range(4)); a3.set_yticklabels([l for _, l in labs]); a3.set_xlabel('IQR başına oran çarpanı (%95 GA)')
a3.legend(frameon=False, fontsize=8); a3.set_title('(d) Negatif binom model: ERA5 ve istasyon')
fig.tight_layout(); fig.savefig(f'{H}/fig/17_ERA5_istasyon.png', dpi=200); plt.close()
json.dump(OUT, open(f'{H}/cikti/dogrulama.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(OUT, ensure_ascii=False, indent=1, default=str))
