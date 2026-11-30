"""Shared style of the figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

for f in font_manager.findSystemFonts(fontpaths=['/usr/share/fonts/opentype/inter']):
    try:
        font_manager.fontManager.addfont(f)
    except Exception:
        pass

INK = '#1f2937'
GRID = '#e5e7eb'
ACCENT = '#7c3aed'
COL = {
    'PSPC': '#7c3aed', 'Cp-Bins': '#0f766e', 'Cp-Spline': '#14b8a6', 'Cp-GBDT': '#65a30d', 'SD-Spec': '#b45309',
    'TabPFN-v2': '#0284c7', 'XGB+phys': '#f59e0b', 'LGBM+phys': '#ea580c', 'IEC-Bin': '#e11d48', 'GPR': '#1e3a8a',
    'Logistic5': '#64748b', 'QRF': '#94a3b8', 'CatBoost': '#a855f7', 'best data-driven': '#64748b', 'LSTM-hist': '#16a34a',
}
LABEL = {'IEC-Bin': 'IEC bins', 'Logistic5': 'Logistic-5', 'SD-Spec': 'Saint-Drenan', 'Cp-Bins': 'Cp bins',
         'Cp-Spline': 'Cp spline', 'Cp-GBDT': 'Cp GBDT', 'best data-driven': 'best baseline', 'LSTM-hist': 'LSTM'}


def lab(m):
    return LABEL.get(m, m)


def setup():
    plt.rcParams.update({
        'font.family': 'Inter', 'font.size': 12, 'axes.titlesize': 13.5, 'axes.titleweight': 'bold',
        'axes.labelsize': 12.5, 'axes.edgecolor': '#9ca3af', 'axes.linewidth': 0.9, 'axes.labelcolor': INK,
        'xtick.color': INK, 'ytick.color': INK, 'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.7, 'axes.axisbelow': True,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300, 'legend.fontsize': 11,
    })


def panel(ax, letter, title, x=-0.02, y=1.10):
    """Rounded purple letter box and bold title above the axes."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13.5, fontweight='bold', color='white', ha='center',
            va='center', bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.3', fc=ACCENT, ec='none'))
    from matplotlib.transforms import ScaledTranslation
    tr = ax.transAxes + ScaledTranslation(16 / 72, 0, ax.figure.dpi_scale_trans)
    ax.text(x, y, title, transform=tr, fontsize=13.5, fontweight='bold', color=INK, ha='left', va='center')
