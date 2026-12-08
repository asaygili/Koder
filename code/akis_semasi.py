"""Makale iş akışı şeması (fig/2_is_akisi.png).
Çalıştırma: python -X utf8 akis_semasi.py   (İngilizce: python -X utf8 fig_en.py akis_semasi.py)
"""
import os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
H = os.path.dirname(os.path.abspath(__file__))
EN = getattr(plt.Figure.savefig, '__name__', '') == 'save'   # fig_en.py altında
T = (lambda en, tr: en) if EN else (lambda en, tr: tr)

plt.rcParams.update({'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(figsize=(10, 6.9)); ax.set_xlim(0, 12); ax.set_ylim(2.0, 10.05); ax.axis('off')
ST = {  # yüz rengi, kenar rengi, başlık rengi
    'data': ('#e4eef8', '#2f6db5', '#1d4f8c'), 'val': ('#fbe8d8', '#c0612b', '#8f4318'),
    'proc': ('#f1f3f6', '#7b8794', '#39424e'), 'ana': ('#e2f1e6', '#2e7d4f', '#1f5a38'), 'out': ('#2f3e55', '#2f3e55', '#ffffff')}

def box(x, y, w, h, title, detail, s, fs=8.2):
    fc, ec, tc = ST[s]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.12', fc=fc, ec=ec, lw=1.1))
    if detail:
        ax.text(x + w / 2, y + h - 0.17, title, ha='center', va='top', fontsize=fs + 0.6, weight='bold', color=tc)
        ax.text(x + w / 2, y + h - 0.44, detail, ha='center', va='top', fontsize=fs - 0.6, color='white' if s == 'out' else '#2b2b2b', linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=fs + 0.6, weight='bold', color=tc, linespacing=1.3)

def arr(x0, y0, x1, y1, c='#55606e'):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=c, lw=1.2, mutation_scale=11, shrinkA=0, shrinkB=0))

# katman bantları ve etiketleri
TIERS = [(8.9, 9.95, T('Data', 'Veri')), (7.6, 8.55, T('Pre-\nprocessing', 'Ön\nişleme')), (6.75, 7.3, T('Integration', 'Birleştirme')),
         (5.15, 6.4, T('Analysis', 'Analiz')), (3.85, 4.8, T('Robustness &\nvalidation', 'Sağlamlık ve\ndoğrulama')), (2.6, 3.5, T('Outcomes', 'Sonuçlar'))]
for i, (y0, y1, lab) in enumerate(TIERS):
    ax.add_patch(Rectangle((0.05, y0 - 0.05), 11.9, y1 - y0 + 0.1, fc='#f7f8fa' if i % 2 == 0 else 'white', ec='none', zorder=-2))
    ax.text(0.68, (y0 + y1) / 2, lab, ha='center', va='center', fontsize=8.6, weight='bold', color='#4a5563', linespacing=1.2)

# 1) veri kaynakları
X0, BW, G = 1.4, 1.92, 0.2
D = [(T('Citizen reports', 'Vatandaş bildirimleri'), T('KODER app, 2020–2025\n6,336 reports, 986 users\nmasked IDs', 'KODER, 2020–2025\n6.336 bildirim, 986 kullanıcı\nmaskeli kimlik'), 'data'),
     (T('ERA5 reanalysis', 'ERA5 yeniden analiz'), T('hourly, 0.25°\nBLH, wind 10/100 m,\nT, RH', 'saatlik, 0,25°\nBLH, rüzgâr 10/100 m,\nT, RH'), 'data'),
     (T('Station observations', 'İstasyon gözlemleri'), T('Çorlu airport\n(MGM 17054, NOAA ISD)\nwind, T, RH', 'Çorlu Havalimanı\n(MGM 17054, NOAA ISD)\nrüzgâr, T, RH'), 'val'),
     (T('GDAS1 + HYSPLIT', 'GDAS1 + HYSPLIT'), T('1° meteorology\nAug–Sep 2021', '1° meteoroloji\nAğu–Eyl 2021'), 'val'),
     (T('OpenStreetMap', 'OpenStreetMap'), T('industrial, wastewater\nand landfill polygons\n(30 facilities)', 'sanayi, atıksu ve\ndepolama poligonları\n(30 tesis)'), 'data')]
xs = [X0 + i * (BW + G) for i in range(5)]
for x, (t, d, s) in zip(xs, D): box(x, 8.9, BW, 1.05, t, d, s, fs=7.9)

# sütunlar (ön işleme → analiz → doğrulama → sonuç)
CX, CW = [1.4, 4.95, 8.5], 3.3
cen = [x + CW / 2 for x in CX]
P = [(T('Complaint quality control', 'Şikayet kalite kontrolü'), T('duplicates, coordinates, user masking\n→ hourly counts, geolocated reports (§2.2)', 'mükerrer, koordinat, kullanıcı maskeleme\n→ saatlik sayımlar, konumlu bildirimler (§2.2)')),
     (T('Meteorological predictors', 'Meteorolojik değişkenler'), T('0–2 h means, vector wind,\nventilation coefficient VC = BLH × U (§2.3)', '0–2 sa ortalamaları, vektörel rüzgâr,\nhavalanma katsayısı VC = BLH × U (§2.3)')),
     (T('Spatial layers', 'Mekânsal katmanlar'), T('facility zones, 3 × 4 ERA5 grid\nfor trajectories (§2.7)', 'tesis bölgeleri, yörüngeler için\n3 × 4 ERA5 ızgarası (§2.7)'))]
for x, (t, d) in zip(CX, P): box(x, 7.6, CW, 0.95, t, d, 'proc')
box(1.4, 6.75, 10.4, 0.55, T('Hourly analysis dataset: complaints × meteorology × facility zones (Oct 2020 – Oct 2025)', 'Saatlik analiz veri seti: şikayetler × meteoroloji × tesis bölgeleri (Ekim 2020 – Ekim 2025)'), '', 'proc', fs=8.3)
A = [(T('A  Hourly count models', 'A  Saatlik sayım modelleri'), T('negative binomial (NB2): calendar,\ndiurnal harmonics, meteorology;\nday-clustered SE; wind-sector CPF\n(§2.4, §2.6)', 'negatif binom (NB2): takvim,\ngün içi harmonikler, meteoroloji;\ngün kümelenmiş SH; rüzgâr sektörü CPF\n(§2.4, §2.6)')),
     (T('B  Episodes and ventilation', 'B  Epizotlar ve havalanma'), T('fixed (≥15 day⁻¹) and adaptive\nepisode definitions; night-time VC;\nlogistic models, cross-validated ROC\n(§2.5)', 'sabit (≥15 gün⁻¹) ve uyarlanır\nepizot tanımları; gece VC;\nlojistik modeller, çapraz doğrulamalı ROC\n(§2.5)')),
     (T('C  Trajectory source attribution', 'C  Yörüngeyle kaynak belirleme'), T('6 h ERA5 back-trajectories;\nseason- and hour-preserving null\nmodel (99 replicates), BH-FDR\n(§2.8)', '6 sa ERA5 geri yörüngeleri;\nmevsim ve saati koruyan boş model\n(99 tekrar), BH-FDR\n(§2.8)'))]
for x, (t, d) in zip(CX, A): box(x, 5.15, CW, 1.25, t, d, 'ana')
V = [(T('Reporting behaviour', 'Bildirim davranışı'), T('user offsets, removal of top users,\nwaking hours, lags, unique users (§2.11)', 'kullanıcı ofseti, en aktif kullanıcılar,\nuyanma saatleri, gecikmeler (§2.11)'), 'proc'),
     (T('Station meteorology', 'İstasyon meteorolojisi'), T('ERA5 vs MGM 17054; models refitted\nwith observed wind, T, RH (§2.3, §3.10)', 'ERA5–MGM 17054 karşılaştırması; modeller\ngözlenen rüzgâr, T, RH ile (§2.3, §3.10)'), 'val'),
     (T('Independent corridor checks', 'Bağımsız koridor sınamaları'), T('HYSPLIT–GDAS1 trajectories (§2.10);\nreported odour type and intensity (§2.9)', 'HYSPLIT–GDAS1 yörüngeleri (§2.10);\nbildirilen koku türü ve şiddeti (§2.9)'), 'val')]
for x, (t, d, s) in zip(CX, V): box(x, 3.85, CW, 0.95, t, d, s)
O = [(T('Meteorological drivers', 'Meteorolojik etkenler'), T('shallow BLH and weak wind raise\ncomplaint rates (IRR, ΔAIC)', 'sığ BLH ve zayıf rüzgâr\nşikayet oranını artırır (IRR, ΔAIC)')),
     (T('Episode regime', 'Epizot rejimi'), T('peak at intermediate-low ventilation:\ntransport, then accumulation', 'orta-düşük havalanmada tepe:\nönce taşınım, sonra birikim')),
     (T('Regional source corridor', 'Bölgesel kaynak koridoru'), T('industrial zones 7–20 km NE\n(zone level, q ≤ 0.03)', 'KD’da 7–20 km’deki sanayi\nbölgeleri (bölge düzeyi, q ≤ 0,03)'))]
for x, (t, d) in zip(CX, O): box(x, 2.6, CW, 0.9, t, d, 'out')

# oklar: veri → ön işleme (doğrulama verisi renkle bağlanır)
arr(xs[0] + BW / 2, 8.9, cen[0], 8.55); arr(xs[1] + BW / 2, 8.9, cen[1], 8.55); arr(xs[4] + BW / 2, 8.9, cen[2], 8.55)
for c in cen:
    arr(c, 7.6, c, 7.3); arr(c, 6.75, c, 6.4); arr(c, 5.15, c, 4.8); arr(c, 3.85, c, 3.5)

ax.legend(handles=[Patch(fc=ST['data'][0], ec=ST['data'][1], label=T('Primary data', 'Birincil veri')),
                   Patch(fc=ST['val'][0], ec=ST['val'][1], label=T('Independent validation data / checks', 'Bağımsız doğrulama verisi / sınaması')),
                   Patch(fc=ST['ana'][0], ec=ST['ana'][1], label=T('Core analyses', 'Ana analizler')),
                   Patch(fc=ST['out'][0], ec=ST['out'][1], label=T('Main findings', 'Ana bulgular'))],
          loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=8, handlelength=1.6)
fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
fig.savefig(f'{H}/fig/2_is_akisi.png', dpi=int(os.environ.get('FIG_DPI', 300)))
plt.close()
