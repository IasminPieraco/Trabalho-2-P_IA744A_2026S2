"""Questão 2 — Curva intensidade-duração e carga capacitiva.
"""
import numpy as np
import matplotlib.pyplot as plt

tau = 1.3    # Constante de tempo (ms)
Vrh = 40.0   # Reobase (mV)
duracoes = np.array([0.5, 1, 2, 5, 10])  # Durações dos estímulos (ms)

amplitudes = Vrh / (1 - np.exp(-duracoes / tau))

t = np.linspace(0.05, 15, 1000)
curva = Vrh / (1 - np.exp(-t / tau))

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(t, curva, color="blue", linewidth=2, label="Curva intensidade-duração")

for duracao, amplitude in zip(duracoes, amplitudes):
    ax.plot([duracao, duracao], [0, amplitude], color="black", linewidth=0.9)
    ax.plot([0, duracao], [amplitude, amplitude], color="black", linewidth=0.9)

    ax.scatter(duracao, amplitude, color="black", marker="s", s=45, zorder=4)
    ax.annotate(f"{duracao:g} ms", (duracao, amplitude),
                xytext=(5, 5), textcoords="offset points", fontsize=8)

    tempo_carga = np.linspace(0, duracao, 150)
    tensao_carga = amplitude * (1 - np.exp(-tempo_carga / tau))
    ax.plot(tempo_carga, tensao_carga, color="red", linewidth=1.5,
            alpha=0.85, label="Carga do capacitor" if duracao == duracoes[0] else None)

ax.set_xlim(0, 15)
ax.set_ylim(0, 150)
ax.set_xticks([0, 1, 2, 5, 10, 15])
ax.set_yticks(np.arange(0, 151, 25))
ax.set_xlabel("Duração do estímulo (ms)")
ax.set_ylabel("Amplitude / tensão (mV)")
ax.set_title("Questão 2 — Curva intensidade-duração e carga capacitiva")
ax.grid(True, alpha=0.25)
ax.legend(loc="upper right", fontsize=8)

fig.tight_layout()
fig.savefig("q2_curva_intensidade_duracao.png", dpi=300, bbox_inches="tight")
plt.show()

print("Duração (ms) | Amplitude limiar (mV)")
for duracao, amplitude in zip(duracoes, amplitudes):
    print(f"{duracao:12.2f} | {amplitude:20.3f}")
