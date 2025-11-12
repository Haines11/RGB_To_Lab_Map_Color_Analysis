# color_analysis_show.py
import numpy as np, polars as pl, matplotlib.pyplot as plt, seaborn as sns
from colour import sRGB_to_XYZ, XYZ_to_Lab
from mpl_toolkits.mplot3d import Axes3D

# ---------- 数据 ----------
rgbs = np.array([[235, 25, 36],
                 [33, 118, 176],
                 [255, 255, 255],
                 [0, 0, 0]]) / 255.0
names = ['perennial', 'Annual', 'White', 'Black']

# ---------- 指标计算 ----------
def metrics(rgb):
    L, a, b = XYZ_to_Lab(sRGB_to_XYZ(rgb))
    warm = float(np.arctan2(b, a) * 180 / np.pi)
    hue = float((np.arctan2(b, a) * 180 / np.pi + 360) % 360)
    return {'Name': '', 'Warmth': warm, 'Hue': hue,
            'Lightness': float(L), 'Chroma': float(np.hypot(a, b))}

df = pl.DataFrame([metrics(c) for c in rgbs])\
       .with_columns(pl.Series(name='Name', values=names))\
       .select(['Name', 'Warmth', 'Hue', 'Lightness', 'Chroma'])
arr = df.select(['Warmth', 'Hue', 'Lightness', 'Chroma']).to_numpy()

# ---------- 1 冷暖-色相散点 ----------
plt.figure(figsize=(5, 4))
for i in range(len(names)):
    plt.scatter(arr[i, 1], arr[i, 0],
                color=rgbs[i], s=200, edgecolor='k', zorder=3)
    plt.text(arr[i, 1], arr[i, 0],
             f'{names[i]}\nH={arr[i,1]:.2f},W={arr[i,0]:.2f}',
             fontsize=9, ha='center')
plt.axhline(0, color='gray', lw=1)
plt.xlabel('Hue'); plt.ylabel('Warmth')
plt.title('Hue vs Warmth (RGB-matched)')
plt.savefig('1_HueWarmth.jpg', dpi=300, bbox_inches='tight')  # 可选
# 不关闭，Sciviewer会自动显示

# ---------- 2 雷达图 ----------
angles = np.linspace(0, 2*np.pi, 4, endpoint=False).tolist()
angles += angles[:1]
cols = ['Warmth', 'Hue', 'Lightness', 'Chroma']
normed = (arr - arr.min(axis=0)) / (arr.ptp(axis=0) + 1e-9)

fig = plt.figure(figsize=(5, 5))
ax = fig.add_subplot(111, projection='polar')
ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
ax.set_thetagrids(np.degrees(angles[:-1]), cols)
for i, name in enumerate(names):
    y = normed[i].tolist() + [normed[i,0]]
    ax.plot(angles, y, label=name, color=rgbs[i], linewidth=2)
    ax.fill(angles, y, color=rgbs[i], alpha=0.15)
ax.set_ylim(0,1); ax.legend(loc='upper right', bbox_to_anchor=(1.25,1))
ax.set_title('Radar Comparison (colors matched)')
plt.savefig('2_Radar.jpg', dpi=300, bbox_inches='tight')

# ---------- 3 3D散点 ----------
fig = plt.figure(figsize=(5,5))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(arr[:,1], arr[:,3], arr[:,2],
           color=rgbs, s=200, edgecolor='k')
for i, txt in enumerate(names):
    ax.text(arr[i,1], arr[i,3], arr[i,2], txt)
ax.set_xlabel('Hue'); ax.set_ylabel('Chroma'); ax.set_zlabel('Lightness')
ax.set_title('3D Color Solid')
plt.savefig('3_3D.jpg', dpi=300, bbox_inches='tight')

# ---------- 4 对比矩阵(Hue) ----------
plt.figure(figsize=(4,3))
hue_diff = np.abs(arr[:, None, 1] - arr[None, :, 1])
hue_diff = np.clip(hue_diff, 0, 180)          # 色相环最短弧
sns.heatmap(hue_diff, annot=True, fmt='.2f',
            xticklabels=names, yticklabels=names,
            cmap='coolwarm', square=True)
plt.title('Hue Contrast Matrix (degrees)')
plt.savefig('4_HueMatrix.jpg', dpi=300, bbox_inches='tight')

# ---------- 全部保持打开，PyCharm Sciviewer 会自动弹出 ----------
plt.show()
