from matplotlib import pyplot as plt, rcParams
from cycler import cycler

text_scale = 1.0 # Increase for poster ~2.5, set to 1 for paper.
fig_scale = 1.0 # Increase for poster ~2.0, set to 1 for paper.

FIG_WIDTH = 7.0 * fig_scale  # width of figure in inches
#FIG_HEIGHT = FIG_WIDTH * 1.4  # height of figure in inches

SUPER_TINY_SIZE = 4 * text_scale
TINY_SIZE = 6 * text_scale
SMALL_SIZE = 8 * text_scale
MEDIUM_SIZE = 10 * text_scale
BIGGER_SIZE = 12 * text_scale
LABEL_SIZE = 10 * text_scale
LINE_WIDTH = 1.0 * fig_scale

plt.rc('font', size=SMALL_SIZE)  # controls default text sizes
plt.rc('axes', titlesize=TINY_SIZE, titleweight='bold')  # fontsize of the axes title
plt.rc('axes', labelsize=TINY_SIZE)  # fontsize of the x and y labels
plt.rc('xtick', labelsize=SUPER_TINY_SIZE)  # fontsize of the tick labels
plt.rc('ytick', labelsize=SUPER_TINY_SIZE)  # fontsize of the tick labels
plt.rc('legend', fontsize=TINY_SIZE)  # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title
plt.rc('font', family='sans-serif')

# rcParams['text.usetex'] = True # TeX rendering
rcParams['axes.spines.top'] = False
rcParams['axes.spines.right'] = False

PLOT_FOLDER = 'Figs/'  # folder path to save plots
DATA_FOLDER = 'Data/'  # folder path for data files

# Colors
READOUT_COLORS = ['tab:purple', '#5e407a']
NEURONS_COLORS = ['#f08013', '#72ba69', '#e52f18', '#3d60aa', 'tab:brown', 'tab:pink']
plt.rc('axes', prop_cycle=cycler(color=['tab:orange', 'tab:green', 'tab:red', 'tab:blue', 'tab:brown', 'tab:pink']))