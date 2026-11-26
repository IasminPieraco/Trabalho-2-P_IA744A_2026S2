"""
QUESTÃO 4 
"""
import os
import csv
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

PASTA = os.path.dirname(os.path.abspath(__file__))

dois_a = np.array([28, 40, 34, 12, 38], dtype=float)
dois_c = np.array([116, 130, 108, 132, 120], dtype=float)
a_cm = (dois_a / 2.0) * 1e-4          # semi-eixo menor, em cm (1 um = 1e-4 cm)
c_cm = (dois_c / 2.0) * 1e-4          # semi-eixo maior, em cm

# Tabela 2: corrente limiar LONGITUDINAL (mA) - linhas = durações, colunas = células
dur_long = np.array([0.46, 1, 2, 5, 7, 10, 15])
I_long = np.array([
    [81.61, 85.59, 83.60, 87.58, 81.61],
    [50.16, 50.96, 54.14, 53.74, 55.73],
    [42.99, 37.42, 41.99, 40.61, 40.61],
    [31.85, 25.48, 31.05, 29.46, 29.46],
    [27.87, 22.69, 30.25, 27.87, 27.87],
    [26.27, 20.30, 27.07, 25.48, 25.48],
    [24.68, 17.91, 25.48, 24.68, 21.50],
])

# Tabela 3: corrente limiar TRANSVERSAL (mA); 0 = não estimulou (descartado)
dur_trans = np.array([5, 7, 10, 15])
I_trans = np.array([
    [83.60, 87.58, 81.61, 99.52, 67.68],
    [76.43, 75.04, 75.64, 91.56, 63.69],
    [71.66, 71.66, 71.66, 87.58, 59.71],
    [67.68, 65.29, 69.67, 87.58, 55.73],
])

# Parâmetros da câmara (tese)
B_CM = 1.0            # raio da câmara: b = 10 mm
H_CM = 0.5            # altura: h = 5 mm
SIGMA = 0.0146        # S/cm (Tyrode)


def campo_V_por_cm(I_mA, b=B_CM, h=H_CM, sigma=SIGMA):
    """Eq. 4.16:  E = 2 I / (b pi sigma h).  I em mA -> E em V/cm."""
    return 2.0 * (I_mA * 1e-3) / (b * np.pi * sigma * h)


def fatores_A_C(a, c, expo=-2):
    """Fatores geométricos de Klee e Plonsey (Eqs. 5.3 e 5.4).
        eps = sqrt(1 - a^2/c^2)
        A = { 1 - 0,5*eps^expo - [0,25*(1-eps^2)*ln((1-eps)/(1+eps))]*eps^-3 }^-1
        C = {     eps^expo + [0,5 *(1-eps^2)*ln((1-eps)/(1+eps))]*eps^-3 }^-1
    """
    eps = np.sqrt(1.0 - (a / c) ** 2)
    ln = np.log((1.0 - eps) / (1.0 + eps))
    A = 1.0 / (1.0 - 0.5 * eps**expo - 0.25 * (1.0 - eps**2) * ln * eps**-3)
    C = 1.0 / (eps**expo + 0.5 * (1.0 - eps**2) * ln * eps**-3)
    return A, C


def modelo_IxD(T, Ymin, tau):
    """Eq. (8) da dedução (Questão 1):  Y(T) = Ymin / (1 - exp(-T/tau))."""
    return Ymin / (1.0 - np.exp(-T / tau))


# CONFERÊNCIAS dos fatores A e C
print("Conferência (i) - célula média da tese (esperado A=1,83 ; C=1,10)")
for ex in (-2, 2):
    A_t, C_t = fatores_A_C(15.99e-4, 56.84e-4, ex)
    print(f"   expoente {ex:+d}: A = {A_t:.2f} ; C = {C_t:.2f}")
print("Conferência (ii) - esfera a/c = 0,99 (esperado A = C = 1,5)")
for ex in (-2, 2):
    A_s, C_s = fatores_A_C(0.99, 1.0, ex)
    print(f"   expoente {ex:+d}: A = {A_s:.3f} ; C = {C_s:.3f}")

# Cálculo de E e V para todos os casos (cada duração x cada célula)
E_long = campo_V_por_cm(I_long)                       # V/cm
E_trans = campo_V_por_cm(I_trans)                     # V/cm


def calcula_V(convencao):
    if convencao == "fisica":
        a, c, expo = a_cm, c_cm, -2
    else: 
        a, c, expo = 2 * a_cm, 2 * c_cm, +2
    A, C = fatores_A_C(a_cm / c_cm * c, c, expo)   
    Vl = E_long * (c * C) * 1e3                       
    Vt = E_trans * (a * A) * 1e3                   
    return Vl, Vt, A, C


V_long, V_trans, A, C = calcula_V("fisica")
print("\nCélula |  a (um) | c (um) |   A   |   C   (convenção física)")
for i in range(5):
    print(f"  {i+1}    | {a_cm[i]*1e4:6.1f}  | {c_cm[i]*1e4:6.1f} | {A[i]:.3f} | {C[i]:.3f}")


def media_sem(M):
    n = M.shape[1]
    return M.mean(axis=1), M.std(axis=1, ddof=1) / np.sqrt(n)


def ajusta(dur, M):
    x = np.repeat(dur, M.shape[1])
    y = M.ravel()
    p0 = [np.min(M), 1.5]
    p, cov = curve_fit(modelo_IxD, x, y, p0=p0, maxfev=20000)
    return p, np.sqrt(np.diag(cov))

t_plot_trans = np.linspace(dur_trans[0], 20, 500)
t_plot_long = np.linspace(dur_long[0], 20, 500)


def desenha(convencao, arquivo):
    Vl, Vt, _, _ = calcula_V(convencao)
    dados = {
        "Corrente (mA)": (I_trans, I_long),
        "Campo elétrico (V/cm)": (E_trans, E_long),
        "Tensão induzida máxima (mV)": (Vt, Vl),
    }
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2))
    resumo = []
    for ax, (titulo, (M_t, M_l)) in zip(axs, dados.items()):
        mt, st = media_sem(M_t)
        ml, sl = media_sem(M_l)
        pt, et = ajusta(dur_trans, M_t)
        pl, el = ajusta(dur_long, M_l)
        resumo.append((titulo, pt, et, pl, el))

        ax.errorbar(dur_trans, mt, yerr=st, fmt="s", color="black", capsize=3,
                    label="Transversal")
        ax.plot(t_plot_trans, modelo_IxD(t_plot_trans, *pt), "-", color="black")
        ax.errorbar(dur_long, ml, yerr=sl, fmt="v", color="red", capsize=3,
                    label="Longitudinal")
        ax.plot(t_plot_long, modelo_IxD(t_plot_long, *pl), "-", color="red")

        ax.set_ylim(0, max(mt.max(), ml.max()) * 1.25)
        ax.set_xlim(0, 20)
        ax.set_xlabel("Duração (ms)")
        ax.set_ylabel(titulo)
        ax.set_title(titulo.split(" (")[0] + " x duração", fontweight="bold")
        ax.legend(loc="upper right")
        txt = (f"Transversal: Ymin = {pt[0]:.3f} ± {et[0]:.3f}\n"
               f"                      τ = {pt[1]:.3f} ± {et[1]:.3f} ms\n"
               f"Longitudinal: Ymin = {pl[0]:.3f} ± {el[0]:.3f}\n"
               f"                      τ = {pl[1]:.3f} ± {el[1]:.3f} ms")
        ax.text(0.97, 0.52, txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, bbox=dict(boxstyle="round", fc="white", ec="0.7"))

    sub = ("convenção do exemplo do professor (2a e 2c como semi-eixos; ε² em A e C)"
           if convencao == "exemplo" else
           "convenção fisicamente validada (semi-eixos a=2a/2, c=2c/2; ε⁻² em A e C)")
    fig.suptitle("Curva intensidade x duração experimental - "
                 r"$Y(T)=Y_{min}/(1-e^{-T/\tau})$ (média ± SEM)" + "\n" + sub,
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA, arquivo), dpi=170)

    print(f"\n=== Parâmetros do ajuste Y = Ymin/(1-exp(-T/tau)) - convenção: {convencao} ===")
    for titulo, pt, et, pl, el in resumo:
        print(f"{titulo}")
        print(f"  Transversal : Ymin = {pt[0]:8.3f} ± {et[0]:.3f} | tau = {pt[1]:.3f} ± {et[1]:.3f} ms")
        print(f"  Longitudinal: Ymin = {pl[0]:8.3f} ± {el[0]:.3f} | tau = {pl[1]:.3f} ± {el[1]:.3f} ms")


arquivo_fisica = os.path.join(PASTA, "q4_curvas_intensidade_duracao_fisica.png")
if os.path.exists(arquivo_fisica):
    os.remove(arquivo_fisica)

desenha("exemplo", "q4_curvas_intensidade_duracao.png")

Vl_ex, Vt_ex, _, _ = calcula_V("exemplo")
Vl_fi, Vt_fi, _, _ = calcula_V("fisica")
with open(os.path.join(PASTA, "q4_resultados.csv"), "w", newline="",
          encoding="utf-8-sig") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["direcao", "duracao_ms", "celula", "I_mA", "E_V_por_cm",
                "V_mV_exemplo", "V_mV_fisica"])
    for nome, dur, I, E, Vex, Vfi in (
            ("longitudinal", dur_long, I_long, E_long, Vl_ex, Vl_fi),
            ("transversal", dur_trans, I_trans, E_trans, Vt_ex, Vt_fi)):
        for i, d in enumerate(dur):
            for j in range(5):
                w.writerow([nome, d, j + 1, f"{I[i, j]:.2f}",
                            f"{E[i, j]:.4f}".replace(".", ","),
                            f"{Vex[i, j]:.3f}".replace(".", ","),
                            f"{Vfi[i, j]:.3f}".replace(".", ",")])

print("\nArquivos salvos em:", PASTA)
plt.show()