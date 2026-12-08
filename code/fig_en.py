"""İngilizce şekiller: bir analiz betiğini çalıştırır, matplotlib metinlerini çevirir, şekilleri fig_en/ altına yazar.
Kullanım: python -X utf8 fig_en.py <betik.py> [betik argümanları]
Betik aynı tohumlarla yeniden çalışır (cikti/ dosyaları aynı değerlerle yeniden yazılır).
"""
import os, sys, runpy, matplotlib
matplotlib.use('Agg')
import matplotlib.text, matplotlib.figure

EXACT = {  # tam eşleşme (yön kısaltmaları, kutu ve gösterge etiketleri)
    'K': 'N', 'KKD': 'NNE', 'KD': 'NE', 'DKD': 'ENE', 'D': 'E', 'DGD': 'ESE', 'GD': 'SE', 'GGD': 'SSE',
    'G': 'S', 'GGB': 'SSW', 'GB': 'SW', 'BGB': 'WSW', 'B': 'W', 'BKB': 'WNW', 'KB': 'NW', 'KKB': 'NNW',
    'Normal': 'Other days', 'Epizot': 'Episode',
    'takvim+meteo': 'calendar + meteorology', 'takvim+meteo+saat': 'calendar + meteorology + diurnal',
}
SUB = [  # alt dize çevirileri; uzunlar önce uygulanır
    ('Günlük şikayet serisi ve epizot günleri', 'Daily complaints and episode days'),
    ('yalnız Poisson-taban epizodu', 'Poisson-baseline episode only'),
    ('≥15/gün', '≥15 day⁻¹'), ('Günlük şikayet', 'Daily complaints'),
    ('Şikayetlerin payı (%)', 'Share of complaints (%)'),
    ('Medyan sınır tabaka yüksekliği (m)', 'Median boundary-layer height (m)'),
    ('Saat (yerel)', 'Hour (local time)'),
    ('Gün içi şikayet dağılımı ve ERA5 sınır tabaka yüksekliği', 'Diurnal distribution of complaints and ERA5 boundary-layer height'),
    ('Temmuz–Ekim: epizot (≥15/gün) ve normal günlerde gece koşulları', 'July–October: night-time conditions on episode (≥15 day⁻¹) and other days'),
    ('Gece BLH (m)', 'Night BLH (m)'), ('Gece rüzgâr (m/s)', 'Night wind (m/s)'), ('Gece RH (%)', 'Night RH (%)'),
    ('Saatlik şikayet oranı çarpanı (IQR artışı başına, %95 GA)', 'Rate ratio of hourly complaints (per IQR increase, 95% CI)'),
    ('Negatif binom model: meteorolojinin etkisi', 'Negative-binomial model: effects of meteorology'),
    ('Sınır tabaka yüksekliği (log)', 'Boundary-layer height (log)'), ('Rüzgâr hızı', 'Wind speed'),
    ('Sıcaklık', 'Temperature'), ('Bağıl nem', 'Relative humidity'),
    ('şikayet) olasılığı\nrüzgârın geldiği yöne göre', 'complaints) hour\nby wind direction'),
    ('CPF: yoğun saat (≥', 'CPF: probability of a high (≥'),
    ('Ortalama saatlik şikayet\n(yarıçap: rüzgâr hızı m/s)', 'Mean hourly complaints\n(radius: wind speed, m/s)'),
    ('şikayet konumu', 'complaint location'), ('şikayet merkezi', 'complaint centroid'),
    ('Gözlenen / beklenen rüzgâr-üstü ışın yoğunluğu', 'Observed / expected upwind-ray density'),
    ('Rüzgâr-üstü geri izleme: olası kaynak bölgeleri\n(>1 = rastgele rüzgâr yönüne göre fazla)',
     'Upwind back-projection: candidate source areas\n(>1 = excess over random wind direction)'),
    ('Olası kaynak bölgeleri ve sanayi alanları', 'Candidate source areas and industrial land'),
    ('sanayi hücrelerinde ort. oran', 'mean ratio in industrial cells'), ('kaydırma testi', 'shift test'),
    ('sanayi (OSM)', 'industrial (OSM)'), ('atıksu arıtma', 'wastewater treatment'), ('depolama', 'landfill'),
    ('Poligonlar: © OpenStreetMap katkıcıları (ODbL). Kinematik 2B yörünge; dikey hareket ve yayılım yok.',
     'Polygons: © OpenStreetMap contributors (ODbL). Kinematic 2D trajectories; no vertical motion or dispersion.'),
    ('Poligonlar: © OpenStreetMap katkıcıları (ODbL)', 'Polygons: © OpenStreetMap contributors (ODbL)'),
    ('© OpenStreetMap katkıcıları (ODbL)', '© OpenStreetMap contributors (ODbL)'),
    ('Yörünge kalış süresi: gözlenen / boş model', 'Trajectory residence time: observed / null'),
    ('6 saatlik geri yörüngeler (ERA5 ', '6-h back-trajectories (ERA5 '),
    (' rüzgârı), boş model: ±30 gün aynı saat\n(etiket: tesis isabet oranı, q<0,05)',
     ' wind); null: same hour, ±30 days\n(labels: facility hit ratio, q<0.05)'),
    ('Şikayet saati', 'Report hour'), ('şikayetin 6 saatlik geri yörüngeleri', 'complaints: 6-h back-trajectories'),
    (' epizodu: ', ' episode: '),
    ('şikayetin HYSPLIT geri yörüngeleri', 'complaints: HYSPLIT back-trajectories'),
    ('IQR başına oran çarpanı', 'rate ratio per IQR'),
    ('Duyarlılık analizleri (NB, gün kümelenmiş %95 GA)', 'Sensitivity analyses (NB, day-clustered 95% CI)'),
    ('En aktif 10 kullanıcı çıkarıldı', 'Top 10 users removed'), ('En aktif 50 kullanıcı çıkarıldı', 'Top 50 users removed'),
    ('Tekil kullanıcı sayısı (saatlik)', 'Hourly unique users'), ('Aktif kullanıcı ofseti (30 gün)', 'Active-user offset (30 days)'),
    ('Sabah 06–09 hariç', 'Excluding 06:00–09:00'), ('Gecikmeli bağımlı değişken (AR2)', 'Lagged outcome (AR2)'),
    ('Ana model', 'Main model'), ('Yalnız ', 'Only '), ('Rüzgâr', 'Wind'),
    ('Deri Organize Sanayi Bölgesi (OSB)', 'Leather OSB'), ('Deri OSB (OSB)', 'Leather OSB'), ('OSB Endüstriyel Atıksu Arıtma Tesisi', 'OSB WWTP'), ('Özel Endüstri Bölgesi', 'Free Zone'),
    ('Organize Sanayi Bölgesi Endüstriyel Atıksu Arıtma Tesisi', 'OSB WWTP'), ('Atıksu Arıtma Tesisi', 'WWTP'),
    ('Organize Sanayi Bölgesi', 'OSB'), ('Arıtma Tesisi', 'WWTP'), ('Çöplüğü', 'landfill'), ('çöplüğü', 'landfill'),
    ('Gıda Sitesi', 'food industry site'), ('Kojenerasyon Santrali', 'cogeneration plant'), ('Evsel ve Endüstriyel', 'municipal & industrial'),
    ('Çalışma alanı: şikayet yoğunluğu ve sanayi alanları', 'Study area: complaint density and industrial land'),
    ('Şikayet sayısı (hücre başına)', 'Complaints per cell'), ('Boylam (°D)', 'Longitude (°E)'), ('Enlem (°K)', 'Latitude (°N)'),
    ('KD koridoru', 'NE corridor'), ('KD koridorundan geçen', 'Crossing NE corridor'), ('Çorlu çöplüğü', 'Çorlu landfill'), ('ÖEB', 'FIZ'),
    ('Kimyasal / çözücü / plastik', 'Chemical / solvent / plastic'), ('Kükürtlü', 'Sulphurous'), ('Atık / atıksu', 'Waste / wastewater'),
    ('Yanma', 'Combustion'), ('Bilinmiyor / diğer', 'Unknown / other'), ('Deri', 'Leather'), ('Diğer', 'Other'),
    ('Koku tanımı', 'Odour descriptor'), ('Koku şiddeti', 'Odour intensity'), ('Bildirilen şiddet (1–6)', 'Reported intensity (1–6)'), ('p < 0,001', 'p < 0.001'),
    ('Havalanma katsayısına göre epizot sıklığı', 'Episode frequency by ventilation coefficient'),
    ('Gece havalanma katsayısı desili (medyan, m² s⁻¹)', 'Night-time ventilation coefficient decile (median, m² s⁻¹)'),
    ('Epizot günü olasılığı (%)', 'Probability of an episode day (%)'), ('Epizot günlerinin ayırt edilmesi (yıl dışarıda ÇD)', 'Discrimination of episode days (leave-one-year-out CV)'),
    ('Yanlış pozitif oranı', 'False positive rate'), ('Doğru pozitif oranı', 'True positive rate'),
    ('Takvim + meteoroloji', 'Calendar + meteorology'), ('Takvim + VC', 'Calendar + VC'), ('Takvim', 'Calendar'),
    ('Katılım: aylık şikayet ve aktif kullanıcı sayısı', 'Participation: monthly complaints and active users'),
    ('Aylık şikayet', 'Monthly complaints'), ('Aylık aktif kullanıcı', 'Monthly active users'), ('Aktif kullanıcı', 'Active users'), ('Şikayet', 'Complaints'),
    ('KODER şikayetleri\n6.336 bildirim, 986 kullanıcı\n2020–2025 (maskeli)', 'KODER complaints\n6,336 reports, 986 users\n2020–2025 (masked)'),
    ('ERA5 saatlik (0,25°)\nBLH, rüzgâr 10/100 m,\nT, RH', 'ERA5 hourly (0.25°)\nBLH, wind 10/100 m,\nT, RH'),
    ('GDAS1 (1°)\nAğu–Eyl 2021', 'GDAS1 (1°)\nAug–Sep 2021'), ('OpenStreetMap\n336 poligon, 30 tesis', 'OpenStreetMap\n336 polygons, 30 facilities'),
    ('Saatlik NB2 modeli\ntakvim + harmonik + meteoroloji\n(gün kümelenmiş SH)', 'Hourly NB2 model\ncalendar + harmonics + meteorology\n(day-clustered SE)'),
    ('Epizot tanımları ve\ngece havalanma katsayısı', 'Episode definitions and\nnight-time ventilation coefficient'),
    ('6 sa geri yörüngeler\nERA5 kinematik / HYSPLIT', '6-h back-trajectories\nERA5 kinematic / HYSPLIT'),
    ('Mevsim–saat korumalı boş model\n(±30 gün, 99 tekrar)\nisabet oranı + BH düzeltmesi', 'Season- and hour-preserving null\n(±30 days, 99 replicates)\nhit ratio + BH correction'),
    ('Meteorolojinin etkisi\n(IRR, AIC)', 'Effect of meteorology\n(IRR, AIC)'), ('Epizot meteorolojisi\nve ayırt edilebilirlik', 'Episode meteorology\nand discrimination'),
    ('Kaynak koridoru\n(bölge düzeyi)', 'Source corridor\n(zone level)'),
    ('Bağımsız doğrulama:\nHYSPLIT, koku tanımı,\nbildirimci yanlılığı', 'Independent checks:\nHYSPLIT, odour descriptors,\nreporter bias'),
    ('Veri', 'Data'), ('Analiz', 'Analysis'), ('Çıktı', 'Output'),
    ('İstasyon rüzgâr hızı (m/s)', 'Station wind speed (m/s)'), ('ERA5 rüzgâr hızı (m/s)', 'ERA5 wind speed (m/s)'),
    ('(a) Saatlik rüzgâr hızı', '(a) Hourly wind speed'), ('Çorlu Havalimanı (MGM 17054)', 'Çorlu Airport (MGM 17054)'),
    ('Medyan rüzgâr hızı (m/s)', 'Median wind speed (m/s)'), ('(b) Gün içi rüzgâr döngüsü', '(b) Diurnal wind cycle'),
    ('Sıklık (%)', 'Frequency (%)'), ('(c) Rüzgâr yönü dağılımı (≥1 m/s)', '(c) Wind-direction distribution (≥1 m/s)'),
    ('İstasyon meteorolojisi', 'Station meteorology'), ('ERA5 meteorolojisi', 'ERA5 meteorology'), ('İstasyon', 'Station'),
    ('IQR başına oran çarpanı (%95 GA)', 'Rate ratio per IQR (95% CI)'),
    ('(d) Negatif binom model: ERA5 ve istasyon', '(d) Negative-binomial model: ERA5 vs station'),
    ('İhtisas ve Karma Su', 'specialised & mixed'), ('Biyolojik', 'biological'), ('O. SB', 'OSB'), ('şikayet', 'complaint'),
]
SUB.sort(key=lambda p: -len(p[0]))

def tr(s):
    if not isinstance(s, str) or not s: return s
    if s in EXACT: return EXACT[s]
    for a, b in SUB: s = s.replace(a, b)
    return s

_set = matplotlib.text.Text.set_text
matplotlib.text.Text.set_text = lambda self, s: _set(self, tr(s) if isinstance(s, str) else s)
_save = matplotlib.figure.Figure.savefig
def save(self, fn, *a, **k):
    fn = str(fn).replace('/fig/', '/fig_en/'); os.makedirs(os.path.dirname(fn), exist_ok=True)
    if os.environ.get('FIG_DPI'): k['dpi'] = int(os.environ['FIG_DPI'])   # dergi teslimi için yüksek çözünürlük
    return _save(self, fn, *a, **k)
matplotlib.figure.Figure.savefig = save

if __name__ == '__main__':
    assert tr('KD') == 'NE' and tr('Velimeşe Organize Sanayi Bölgesi') == 'Velimeşe OSB'
    script = os.path.abspath(sys.argv[1]); sys.argv = [script] + sys.argv[2:]
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name='__main__')
