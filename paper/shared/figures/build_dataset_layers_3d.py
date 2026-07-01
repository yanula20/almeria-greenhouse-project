#!/usr/bin/env python3
"""Build the Figure-1 teaser: three co-registered dataset layers as hovering
3D sheets above a shared ground footprint. Self-contained (crops the QC
overview, then composes the figure). Outputs dataset_layers_3d.pdf next to
this script. Run: python3 build_dataset_layers_3d.py"""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.patches import Polygon
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "..", "docs", "qc",
                   "PNOA_MA_OF_ETRS89_HU30_h25_1058_2", "01_overview.png")

def crop_panels(path):
    im = Image.open(path).convert("RGB"); W,H = im.size; pw = W/3.0
    top, bot = 58, 74; out=[]
    for i in range(3):
        x0=int(i*pw); box=(x0+100, top, x0+int(pw)-38, H-bot)
        c=im.crop(box); w,h=c.size; s=min(w,h)
        c=c.crop(((w-s)//2,(h-s)//2,(w-s)//2+s,(h-s)//2+s)); out.append(np.asarray(c))
    return out

aerial, sat, lab = crop_panels(SRC)
u = np.array([3.5,0.0]); v = np.array([1.30,0.92])
corners = lambda O: (lambda O: np.array([O,O+u,O+u+v,O+v]))(np.array(O,float))
def place(ax,img,O,z):
    O=np.array(O,float)
    M=mtransforms.Affine2D(matrix=np.array([[u[0],v[0],O[0]],[u[1],v[1],O[1]],[0,0,1]]))
    ax.imshow(img,extent=(0,1,0,1),transform=M+ax.transData,origin='upper',
              zorder=z,interpolation='lanczos',clip_on=False)

fig=plt.figure(figsize=(7.6,3.5),dpi=300)
ax=fig.add_axes([0,0,1,1]); ax.set_axis_off()
ax.set_xlim(-0.2,10.2); ax.set_ylim(-0.5,6.2); ax.set_aspect('equal')
X0=0.35
layers=[(aerial,4.25,"#E07A3E","Aerial orthophoto","PNOA · 0.25 m/px · RGB"),
        (sat,2.80,"#2E8FA8","Satellite","Sentinel-2 · 10 m/px · 10 bands"),
        (lab,1.35,"#C0392B","Greenhouse labels","REDIAM polygons")]
labelx = X0+u[0]+v[0]+0.35
cT=corners((X0,layers[0][1])); cG=corners((X0,0.0))
for k in range(4):
    ax.plot([cT[k,0],cG[k,0]],[cT[k,1],cG[k,1]],color="#9aa0a6",lw=0.9,ls=(0,(4,3)),zorder=1)
    ax.scatter(cG[k,0],cG[k,1],s=6,color="#6f6450",zorder=3)
gc=corners((X0,0.0))
ax.add_patch(Polygon(gc,closed=True,facecolor="#D9CBB2",edgecolor="#6f6450",lw=1.5,zorder=2))
ax.text(labelx,(gc[1,1]+gc[2,1])/2,"Same 640×640 m\nground footprint",
        fontsize=8,va='center',ha='left',color="#4a4a4a",style='italic')
for img,Z,acc,title,sub in sorted(layers,key=lambda r:r[1]):
    O=(X0,Z); z=int(10+Z*2); place(ax,img,O,z); cc=corners(O)
    ax.add_patch(Polygon(cc,closed=True,fill=False,edgecolor=acc,lw=2.2,zorder=z+1))
    ymid=(cc[1,1]+cc[2,1])/2
    ax.plot([(cc[1,0]+cc[2,0])/2,labelx-0.12],[ymid,ymid],color=acc,lw=1.0,zorder=z+1)
    ax.scatter([labelx-0.12],[ymid],s=14,color=acc,zorder=z+1)
    ax.text(labelx,ymid+0.13,title,fontsize=9.5,weight='bold',color="#1f1f1f",va='bottom')
    ax.text(labelx,ymid-0.05,sub,fontsize=7.6,color="#555",va='top')
fig.savefig(os.path.join(HERE,"dataset_layers_3d.pdf"),transparent=True,bbox_inches='tight',pad_inches=0.05)
fig.savefig(os.path.join(HERE,"dataset_layers_3d.png"),transparent=True,bbox_inches='tight',pad_inches=0.05,dpi=300)
print("wrote dataset_layers_3d.pdf / .png")
