"""
Questão 3 - Campo elétrico na câmara de estimulação
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  

PASTA = os.path.dirname(os.path.abspath(__file__))

B = 1.0              # raio normalizado (x, y em fração do raio da câmara)
TOL_MOD = 0.01       # tolerância do módulo: 1 %
TOL_FASE = 1.0       # tolerância da fase: 1 grau
N = 800              # resolução da malha (par => não cai exatamente nos fios)
CLIP_3D = 6.0        # corte do eixo z no gráfico 3D (a tese usa ~5,9)



def campo_normalizado(x, y, b=B):
    den = (x**2 + (y + b)**2) * (x**2 + (y - b)**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        fator = b**2 / den
        Ex = fator * (-2.0 * x * y)
        Ey = fator * (x**2 - y**2 + b**2)
    return Ex, Ey


def modulo_e_fase(x, y, b=B):
    Ex, Ey = campo_normalizado(x, y, b)
    modulo = np.hypot(Ex, Ey)
    fase = np.degrees(np.arctan2(Ex, Ey))
    return modulo, fase

x = np.linspace(-B, B, N)
y = np.linspace(-B, B, N)
X, Y = np.meshgrid(x, y)
dentro = (X**2 + Y**2) <= B**2

MOD, FASE = modulo_e_fase(X, Y)
MOD = np.where(dentro, MOD, np.nan)
FASE = np.where(dentro, FASE, np.nan)

# Regiões pedidas
#   (a) |E|/|E(0,0)| dentro de 1 %  ->  0,99 <= razão <= 1,01
#   (b) |fase| <= 1 grau (a fase no centro é 0 grau)
reg_mod = np.abs(MOD - 1.0) <= TOL_MOD
reg_fase = np.abs(FASE - 0.0) <= TOL_FASE
reg_ambas = reg_mod & reg_fase & dentro

# Verificação analítica ao longo dos eixos (Eqs. 4.18 e 4.20)
# Eq. 4.18 (y=0):  1/(1+x^2) = 0,99  ->  x = sqrt(1/0,99 - 1)
x_lim = np.sqrt(1.0 / (1.0 - TOL_MOD) - 1.0)
# Eq. 4.20 (x=0):  1/(1-y^2) = 1,01  ->  y = sqrt(1 - 1/1,01)
y_lim = np.sqrt(1.0 - 1.0 / (1.0 + TOL_MOD))
R_circ = min(x_lim, y_lim)

R_ok = np.sqrt(X**2 + Y**2)
R_num = np.nanmin(np.where(~reg_ambas & dentro, R_ok, np.nan))

print("=" * 66)
print("Resultados (coordenadas em fração do raio b)")
print("=" * 66)
print(f"Limite em x (Eq. 4.18, y=0): |x| <= {x_lim:.4f} b")
print(f"Limite em y (Eq. 4.20, x=0): |y| <= {y_lim:.4f} b")
print(f"Raio do maior círculo central dentro de 1 % (analítico): {R_circ:.4f} b")
print(f"Raio do maior círculo central dentro de 1 % e 1 grau (malha): {R_num:.4f} b")
print(f"Fase máxima dentro desse círculo: "
      f"{np.nanmax(np.abs(FASE[(R_ok <= R_circ) & dentro])):.3f} graus")
for b_mm in (20.0, 10.0):
    area = np.pi * (R_circ * b_mm) ** 2
    print(f"Câmara b = {b_mm:4.1f} mm -> raio da região = "
          f"{R_circ*b_mm:5.2f} mm, área de trabalho ~ {area:5.1f} mm^2")
print("(A tese reporta ~12 mm^2 para b=20 mm e ~3 mm^2 para b=10 mm)")

# Fig. 4.4 da tese:
#   * superfície 3D de |E|/|E(0,0)| (Eq. 4.14 normalizada por Eq. 4.16)
#   * região de trabalho (|E| varia <= 1 % E fase varia <= 1 grau) em VERDE,
#     sobre a própria superfície;
#   * contornos de 1 % no módulo (preto) e de 1 grau na fase (vermelho)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

fig = plt.figure(figsize=(12, 7.5))
ax = fig.add_subplot(111, projection="3d", computed_zorder=False)

Zfull = np.where(dentro, np.minimum(MOD, CLIP_3D), 0.0)  
norm = matplotlib.colors.Normalize(vmin=0.0, vmax=CLIP_3D)
cmap = plt.cm.jet
cores = cmap(norm(np.nan_to_num(Zfull, nan=0.0)))
cores[reg_ambas] = (0.0, 1.0, 0.0, 1.0)                   

ax.plot_surface(X, Y, Zfull, facecolors=cores, linewidth=0, antialiased=False,
                rstride=2, cstride=2, shade=False, zorder=1)
ax.plot_wireframe(X, Y, Zfull, rstride=14, cstride=14, color="k",
                  linewidth=0.25, alpha=0.4, zorder=2)


def linhas_sobre_superficie(campo, niveis, cor, estilo="-", lw=2.0):
    tmp = plt.figure()
    cs = tmp.add_subplot(111).contour(X, Y, campo, levels=niveis)
    for segs in cs.allsegs:
        for seg in segs:
            xs, ys = seg[:, 0], seg[:, 1]
            zs, _ = modulo_e_fase(xs, ys)
            zs = np.minimum(zs, CLIP_3D) + 0.06
            ax.plot(xs, ys, zs, color=cor, ls=estilo, lw=lw, zorder=10)
    plt.close(tmp)


linhas_sobre_superficie(MOD, [1 - TOL_MOD, 1 + TOL_MOD], "black")      # 1 % no módulo
linhas_sobre_superficie(FASE, [-TOL_FASE, TOL_FASE], "red")            # 1 grau na fase

ax.set_xlabel("x (fração do raio)\n(eixo transversal aos eletrodos)", labelpad=10)
ax.set_ylabel("y (fração do raio)\n(eixo que une os eletrodos)", labelpad=10)
ax.set_zlabel(r"$|E|\,/\,|E(0,0)|$")
ax.set_zlim(0, CLIP_3D)
ax.set_title("Módulo do campo elétrico $|E|$ no interior da câmara de estimulação\n"
             "(normalizado pelo campo no centro da câmara, E(0,0))", fontsize=13)
ax.view_init(elev=24, azim=-28)

mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
fig.colorbar(mappable, ax=ax, shrink=0.6, pad=0.06, label=r"$|E|/|E(0,0)|$")
ax.legend(handles=[
    Patch(color="lime", label="Região de trabalho: |E| ≤ 1 % e fase ≤ 1°"),
    Line2D([0], [0], color="black", lw=2, label="Contorno de ±1 % no módulo"),
    Line2D([0], [0], color="red", lw=2, label="Contorno de ±1° na fase"),
], loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(PASTA, "q3_modulo_3d.png"), dpi=170)

print("Figura salva em:", PASTA)
plt.show()  