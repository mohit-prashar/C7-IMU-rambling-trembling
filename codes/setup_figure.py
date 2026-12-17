import sys
from pathlib import Path
import matplotlib
if 'ipykernel' not in sys.modules: matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle, Ellipse, Polygon, FancyBboxPatch
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIG_DIR

# Figure style
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 16,
    'svg.fonttype': 'none', 'pdf.fonttype': 42
})
INK = '#222222'
BODY = '#eeeeee'
VEST = '#9db6c7'
SENSOR = '#c44e39'
PLATE = '#eeeeee'
EDGE = '#737373'
LEFT, RIGHT = '#b5cfe2', '#dedede'

FIG_W, FIG_H = 12.4, 4.5
fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor='white')
A_XLIM, A_YLIM = (-.95, 2.95), (-.48, 4.45)
B_XLIM, B_YLIM = (-1.30, 8.95), (-.48, 3.30)
a = fig.add_axes([.005, .08, .30, .82])
# panel B sized to its data so that its bottom line lines up with panel A
B_W = .645
B_H = B_W*FIG_W*(B_YLIM[1]-B_YLIM[0])/(B_XLIM[1]-B_XLIM[0])/FIG_H
b = fig.add_axes([.335, .08, B_W, B_H])
for ax in (a,b):
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
a.set(xlim=A_XLIM, ylim=A_YLIM)
b.set(xlim=B_XLIM, ylim=B_YLIM)
fig.text(.014, .96, 'A', fontsize=22, weight='bold', va='top', color=INK)
fig.text(.335, .96, 'B', fontsize=22, weight='bold', va='top', color=INK)

# Smooth closed outlines: start, then cubic Bezier segments

def outline(ax, start, segments, color, z=2, mirror=1):
    vertices = [start] + [p for seg in segments for p in seg] + [start]
    vertices = [(mirror*x, y) for x,y in vertices]
    codes = [MplPath.MOVETO] + [MplPath.CURVE4]*(3*len(segments)) + [MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(vertices,codes), facecolor=color,
                           edgecolor=INK, lw=1.0, zorder=z, joinstyle='round'))

def polygon(ax, points, color, z=0):
    ax.add_patch(Polygon(points, closed=True, facecolor=color,
                         edgecolor=EDGE, lw=.9, zorder=z))

def label(ax, xy, xytext, text):
    ax.annotate(text, xy=xy, xytext=xytext, ha='left', va='center',
                fontsize=16, color=INK, linespacing=1.2, zorder=10,
                arrowprops=dict(arrowstyle='-', color=INK, lw=.9,
                                shrinkA=4, shrinkB=0, connectionstyle='arc3,rad=0'))

# A: posterior view
# One plate under each foot; each foot sits at the centre of its plate's top face.
PW, SKEW, FRONT, BACK, THICK = .54, .11, .07, .33, .10
for fx in (-.29,.29):
    x = fx - PW/2 - SKEW/2
    polygon(a, [(x,FRONT),(x+PW,FRONT),(x+PW+SKEW,BACK),(x+SKEW,BACK)], PLATE)
    polygon(a, [(x,FRONT),(x+PW,FRONT),(x+PW,FRONT-THICK),(x,FRONT-THICK)], '#d1d1d1')

for s in (-1,1):
    # Legs
    outline(a, (.04,2.04), [
        ((.02,1.78),(.06,1.40),(.11,1.12)),
        ((.15,.82),(.14,.48),(.19,.25)),
        ((.24,.20),(.34,.20),(.40,.25)),
        ((.44,.54),(.39,.84),(.44,1.14)),
        ((.48,1.48),(.51,1.79),(.43,2.04)),
        ((.30,2.12),(.15,2.12),(.04,2.04))], BODY, mirror=s)
    a.add_patch(Ellipse((s*.29,(FRONT+BACK)/2),.30,.17,facecolor='#777777',edgecolor=INK,lw=1,zorder=3))
    # Arms and hands
    outline(a, (.39,3.38), [
        ((.59,3.41),(.67,3.27),(.69,3.08)),
        ((.72,2.85),(.71,2.63),(.76,2.40)),
        ((.80,2.26),(.79,2.15),(.72,2.12)),
        ((.66,2.10),(.62,2.21),(.62,2.32)),
        ((.57,2.58),(.56,2.78),(.52,2.95)),
        ((.46,3.08),(.40,3.18),(.39,3.38))], BODY, mirror=s)

# Torso and neck
outline(a, (-.15,3.70), [
    ((-.16,3.52),(-.23,3.45),(-.43,3.38)),
    ((-.54,3.22),(-.40,2.85),(-.37,2.64)),
    ((-.35,2.42),(-.45,2.19),(-.44,2.03)),
    ((-.25,1.93),(.25,1.93),(.44,2.03)),
    ((.45,2.19),(.35,2.42),(.37,2.64)),
    ((.40,2.85),(.54,3.22),(.43,3.38)),
    ((.23,3.45),(.16,3.52),(.15,3.70)),
    ((.08,3.76),(-.08,3.76),(-.15,3.70))], BODY, z=3)

a.add_patch(Ellipse((0,3.91),.57,.72,facecolor=BODY,edgecolor=INK,lw=1,zorder=4))

# Vest, including the upper back where the sensor is attached
outline(a, (-.43,3.37), [
    ((-.34,3.43),(-.23,3.49),(-.16,3.48)),
    ((-.08,3.40),(.08,3.40),(.16,3.48)),
    ((.23,3.49),(.34,3.43),(.43,3.37)),
    ((.44,3.19),(.36,3.03),(.36,2.79)),
    ((.35,2.59),(.40,2.38),(.40,2.22)),
    ((.20,2.19),(-.20,2.19),(-.40,2.22)),
    ((-.40,2.38),(-.35,2.59),(-.36,2.79)),
    ((-.36,3.03),(-.44,3.19),(-.43,3.37))], VEST, z=5)
a.plot([0,0],[2.28,3.19], color='#7891a0',lw=.8,zorder=6)
a.add_patch(FancyBboxPatch((-.10,3.23),.20,.20,
            boxstyle='round,pad=0,rounding_size=.018',facecolor=SENSOR,
            edgecolor=INK,lw=1,zorder=7))
label(a,(.10,3.33),(.96,3.33),'C7 IMU\n(Shimmer3)')
label(a,(.36,2.52),(.96,2.52),'Fitted vest\n(no added load)')
label(a,(.57,.17),(.96,.67),'Adjacent AMTI OR6-7\nforce plates')
a.text(0,-.40,'Posterior view',ha='center',va='center',color=INK)

# B: superior view
# Foot outline, toes upward; mirror the shape for the opposite foot.
verts = [(0,-.40),(-.12,-.40),(-.15,-.29),(-.14,-.16),
         (-.13,-.04),(-.21,.12),(-.20,.27),
         (-.19,.40),(.01,.45),(.13,.37),
         (.24,.28),(.15,.12),(.12,.01),
         (.08,-.13),(.16,-.32),(0,-.40),(0,-.40)]
codes = [MplPath.MOVETO]+[MplPath.CURVE4]*15+[MplPath.CLOSEPOLY]
foot_path = MplPath(verts,codes)

FOOT_SCALE = .66     # feet scaled so two fit heel-to-toe on one plate

def foot(ax,x,y,side):
    t = Affine2D().scale((1 if side=='L' else -1)*FOOT_SCALE,FOOT_SCALE).translate(x,y)+ax.transData
    ax.add_patch(PathPatch(foot_path,transform=t,facecolor=LEFT if side=='L' else RIGHT,
                           edgecolor=INK,lw=.95,zorder=3))
    ax.text(x,y-.01,side,ha='center',va='center',fontsize=11,color=INK,zorder=4)

# AMTI OR6-7 top surface: 46.4 cm (ML) x 50.8 cm (AP)
PLATE_W = 1.15
PLATE_L = PLATE_W*50.8/46.4
PLATE_Y = 2.10

def plate(ax,cx):
    ax.add_patch(Rectangle((cx-PLATE_W/2,PLATE_Y-PLATE_L/2),PLATE_W,PLATE_L,facecolor=PLATE,edgecolor=EDGE,lw=.9))

centers=[0,2.45,4.40,6.35,8.30]
names=['Quiet','Tandem R','Tandem L','One-Foot R','One-Foot L']
for i,(x,name) in enumerate(zip(centers,names)):
    if i==0:
        for dx,side in [(-(PLATE_W/2+.03),'L'),(PLATE_W/2+.03,'R')]:
            plate(b,x+dx)
            foot(b,x+dx,PLATE_Y,side)
    else:
        plate(b,x)
        if i in (1,2):
            front,back=('R','L') if i==1 else ('L','R')
            foot(b,x,PLATE_Y+.29,front)
            foot(b,x,PLATE_Y-.29,back)
        else:
            foot(b,x,PLATE_Y,'R' if i==3 else 'L')
    b.text(x,PLATE_Y-PLATE_L/2-.22,name,ha='center',va='top',color=INK)
# View and foot abbreviations
b.text(3.83,-.40,'Superior view · L = left foot; R = right foot',
       ha='center',va='center',fontsize=16,color=INK)

# Export (600 dpi PNG and LZW-compressed TIFF, RGB)
FIG_DIR.mkdir(parents=True, exist_ok=True)
png = FIG_DIR / 'Figure1.png'
fig.savefig(png, dpi=600, facecolor='white', transparent=False)
with Image.open(png) as img:
    rgb = img.convert('RGB')
rgb.save(png, dpi=(600, 600))
rgb.save(FIG_DIR / 'Figure1.tif', dpi=(600, 600), compression='tiff_lzw')
plt.show() if 'ipykernel' in sys.modules else plt.close(fig)
print('Done. Figure 1 written to:', FIG_DIR)
