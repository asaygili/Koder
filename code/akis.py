"""Makale şeması: ERA5–HYSPLIT örnek gece birleşik paneli (fig/16_ornek_gece_ERA5_HYSPLIT.png).
Çalıştırma: python -X utf8 akis.py   (İngilizce: python -X utf8 fig_en.py akis.py)
"""
import os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
H = os.path.dirname(os.path.abspath(__file__))

# iş akışı şeması akis_semasi.py içinde

# ---- ERA5 ve HYSPLIT örnek gece yan yana ----
sub = 'fig_en' if getattr(plt.Figure.savefig, '__name__', '') == 'save' else 'fig'   # fig_en.py altında İngilizce kaynak görüntüleri
A, Bm = plt.imread(f'{H}/{sub}/11_ornek_gece_10m.png'), plt.imread(f'{H}/{sub}/12_hysplit_ornek_gece.png')
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for a_, im, t in zip(axs, (A, Bm), ('(a)', '(b)')):
    a_.imshow(im); a_.axis('off'); a_.text(0.01, 0.99, t, transform=a_.transAxes, va='top', fontsize=12, weight='bold')
fig.tight_layout(); fig.savefig(f'{H}/fig/16_ornek_gece_ERA5_HYSPLIT.png', dpi=200); plt.close()
