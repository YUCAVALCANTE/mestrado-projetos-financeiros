"""Reproduz todas as tabelas e figuras da dissertação.

Uso: python reproduzir.py
Gera resultados/*.csv (tabelas, em português) e docs/img/*.png (figuras da página).
Leva cerca de 1 a 2 minutos (50 mil caminhos × 3 modelos × 21 configurações).
"""

from __future__ import annotations

import csv
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent / "src"))
import fdr  # noqa: E402

RES = fdr.RAIZ / "resultados"
IMG = fdr.RAIZ / "docs" / "img"
RES.mkdir(exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)
CORES = {"Brasil": "#cf2a15", "México": "#151515", "Índia": "#b8923a"}
MODELOS = {"Ingênuo": 0, "Deriva": 1, "AR(1)": 2}

plt.rcParams.update({
    # Paleta dos cartazes: fundo transparente, tinta, vermelho e ouro
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "text.color": "#151515",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#151515", "axes.linewidth": 1.4, "axes.labelcolor": "#66635c",
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": "#151515",
    "grid.alpha": 0.14, "xtick.color": "#66635c", "ytick.color": "#66635c",
    "xtick.major.size": 0, "ytick.major.size": 0, "figure.dpi": 200, "savefig.bbox": "tight",
    "savefig.transparent": True, "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.titlelocation": "left", "axes.titlepad": 14, "axes.titlecolor": "#151515",
})


def salvar_csv(nome: str, cabecalho: list[str], linhas: list[list]) -> None:
    with open(RES / nome, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cabecalho)
        w.writerows(linhas)


def quebra(s: str, largura: int = 40) -> str:
    return textwrap.fill(s, largura)


def fig(nome: str) -> None:
    plt.savefig(IMG / nome)
    plt.close()


S = fdr.carregar_cambio()
anos = np.arange(2000, 2023)
prev = fdr.validar_previsoes(S)

# Tabela 4 e figura 1 ---------------------------------------------------------------------
d = np.diff(np.log(S), axis=0)
salvar_csv("t4_estatisticas_cambio.csv", ["pais", "cambio_2000", "cambio_2022",
                                          "media_var_log_pct", "desvio_pct"],
           [[p, S[0, c], S[-1, c], round(d[:, c].mean() * 100, 2),
             round(d[:, c].std(ddof=1) * 100, 2)] for c, p in enumerate(fdr.PAISES)])
plt.figure(figsize=(4.9, 3.7))
for c, p in enumerate(fdr.PAISES):
    plt.plot(anos, S[:, c] / S[0, c] * 100, label=p, color=CORES[p], lw=2)
plt.axhline(100, color="#888", lw=0.8)
plt.title(quebra("Câmbio anual médio, 2000 = 100 (moeda local por dólar)"))
plt.legend(frameon=False)
fig("f1_cambio.png")

# Tabelas 5 e 6, figura 2 -----------------------------------------------------------------
linhas = []
for c, p in enumerate(fdr.PAISES):
    for m, k in MODELOS.items():
        linhas.append([p, m, round(prev.mae[c, k], 2), round(prev.rmse[c, k], 2),
                       round(prev.pesos[c, k] * 100, 1)])
salvar_csv("t5_t6_previsao.csv", ["pais", "modelo", "mae_x100", "rmse_x100", "peso_pct"], linhas)
plt.figure(figsize=(4.9, 3.7))
x = np.arange(3)
for k, (m, j) in enumerate(MODELOS.items()):
    plt.bar(x + (k - 1) * 0.26, prev.rmse[:, j], 0.26, label=m,
            color=["#b9b1a0", "#cf2a15", "#151515"][k])
plt.xticks(x, fdr.PAISES)
plt.ylabel("RMSE × 100 (pontos log)")
plt.title(quebra("Erro de previsão fora da amostra, 2011–2022: a deriva vence nos três países"))
plt.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(-0.02, -0.08))
fig("f2_rmse.png")

# Tabelas 9 e 10, figura 3 ----------------------------------------------------------------
det = fdr.deterministico()
salvar_csv("t9_deterministico.csv", ["pais", "cenario", "vpl_usd_mi", "tir_pct"],
           [[r["pais"], r["cenario"], round(r["vpl"], 2), round(r["tir"] * 100, 2)] for r in det])
salvar_csv("t10_equilibrio.csv", ["pais", "depreciacao_equilibrio_pct", "vpl_taxa_13_dep_5"],
           [[p, round(fdr.depreciacao_equilibrio(c) * 100, 2), round(fdr.vpl(0.05, 0.13), 2)]
            for c, p in enumerate(fdr.PAISES)])
plt.figure(figsize=(7, 3.4))
deltas = np.linspace(-0.02, 0.14, 100)
for c, p in enumerate(fdr.PAISES):
    plt.plot(deltas * 100, [fdr.vpl(x, fdr.TAXAS[c]) for x in deltas], color=CORES[p], lw=2,
             label=f"{p} (equilíbrio {fdr.depreciacao_equilibrio(c) * 100:.2f}%)".replace(".", ","))
plt.axhline(0, color="#111", lw=0.8)
plt.xlabel("Depreciação anual da moeda local (log, %)")
plt.ylabel("VPL (USD milhões)")
plt.title("Quanto de depreciação o projeto aguenta")
plt.legend(frameon=False)
fig("f3_sensibilidade.png")

# Tabelas 11, 12 e 13, figura 4 -----------------------------------------------------------
sim = fdr.simular(S, prev)
linhas = []
for c, p in enumerate(fdr.PAISES):
    for m in sim.conv:
        r = fdr.resumo(fdr.distribuicao(sim, m, c))
        linhas.append([p, m, *(round(r[k], 2) for k in ("media", "p05", "mediana", "p95",
                                                         "perda", "ltm5"))])
salvar_csv("t11_t12_monte_carlo.csv", ["pais", "cambio", "media", "p05", "mediana", "p95",
                                        "perda_pct", "media_cauda_5pct"], linhas)
salvar_csv("t13_estresse.csv", ["pais", "vpl_estresse"],
           [[p, round(-12 + float(np.sum((fdr.B * 0.75 + fdr.TERM) / 1.3
                                          / (1 + fdr.TAXAS[c]) ** fdr.T)), 2)]
            for c, p in enumerate(fdr.PAISES)])
plt.figure(figsize=(7, 3.6))
bins = np.linspace(-7, 8, 80)
for c, p in enumerate(fdr.PAISES):
    v = fdr.distribuicao(sim, "Deriva histórica", c)
    plt.hist(v, bins=bins, histtype="step", lw=1.8, color=CORES[p], density=True,
             label=f"{p}: perda em {(v < 0).mean() * 100:.1f}% dos caminhos".replace(".", ","))
plt.axvline(0, color="#111", lw=0.8)
plt.xlabel("VPL (USD milhões)")
plt.yticks([])
plt.title("50 mil caminhos de Monte Carlo (deriva histórica)")
plt.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(-0.02, -0.16))
fig("f4_distribuicao.png")

# Tabela 14, figuras 5 e 6 ----------------------------------------------------------------
linhas, grades = [], {}
for c, p in enumerate(fdr.PAISES):
    grades[p] = fdr.grade_robusta(sim, c)
    for g in grades[p]:
        linhas.append([p, int(round(g["h"] * 100)), round(g["media"], 2), round(g["perda"], 1),
                       round(g["ltm5"], 2), "sim" if g["passa"] else "não"])
salvar_csv("t14_fronteira_exposicao.csv", ["pais", "vinculo_usd_pct", "pior_media",
                                           "pior_perda_pct", "pior_cauda", "aprovado"], linhas)
for nome, chave, limite, titulo, rotulo in [
    ("f5_perda.png", "perda", 25, "Pior probabilidade de perda entre os 3 modelos de câmbio",
     "probabilidade de VPL < 0 (%)"),
    ("f6_cauda.png", "ltm5", -3, "Pior média dos 5% piores caminhos", "USD milhões"),
]:
    plt.figure(figsize=(4.9, 3.7))
    for p, g in grades.items():
        plt.plot([x["h"] * 100 for x in g], [x[chave] for x in g], color=CORES[p], lw=2, label=p)
    plt.axhline(limite, color="#66635c", ls="--", lw=1.2, label="limite da política de risco")
    plt.xlabel("Fluxo vinculado ao dólar (%)")
    plt.ylabel(rotulo)
    plt.title(quebra(titulo))
    plt.legend(frameon=False, fontsize=9, ncol=2, loc="upper left", bbox_to_anchor=(-0.02, -0.18))
    fig(nome)

# Tabela 15, figura 7 ---------------------------------------------------------------------
linhas, tetos = [], {p: [] for p in fdr.PAISES}
hs = np.round(np.arange(0, 1.0001, 0.05), 2)
for c, p in enumerate(fdr.PAISES):
    for h in hs:
        k, lim = fdr.teto_capital(sim, c, float(h))
        tetos[p].append(k)
        if h in (0, 0.5, 1.0):
            linhas.append([p, int(h * 100), round(k, 2), round((1 - k / 10) * 100, 1), lim])
salvar_csv("t15_teto_capital.csv", ["pais", "vinculo_usd_pct", "teto_usd_mi", "reducao_pct",
                                    "limite_ativo"], linhas)
plt.figure(figsize=(7, 3.4))
for p in fdr.PAISES:
    plt.plot(hs * 100, tetos[p], color=CORES[p], lw=2, label=p)
plt.axhline(10, color="#111", lw=0.8, label="orçamento original (USD 10 mi)")
plt.xlabel("Parcela do fluxo operacional vinculada ao dólar (%)")
plt.ylabel("Capital máximo admissível (USD mi)")
plt.title("Fronteira inversa: quanto investir para passar na política de risco")
plt.legend(frameon=False, fontsize=8.5)
fig("f7_teto_capital.png")

print("Tabelas em", RES, "| figuras em", IMG)
