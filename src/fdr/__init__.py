"""Reprodução da dissertação "Critical Analysis of Financial Projects" (Universidad Isabel I, 2023).

Cada função segue o Apêndice B (especificação computacional reproduzível) da dissertação:
B.1 validação das previsões de câmbio, B.2 modelo determinístico, B.3 caminhos históricos,
B.4 ensemble de previsão, B.5 grade de decisão robusta (FDR) e B.6 fronteira inversa de capital.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

RAIZ = Path(__file__).resolve().parents[2]
PAISES = ("Brasil", "México", "Índia")
TAXAS = np.array([0.1457, 0.1289, 0.1334])  # taxas mínimas de atratividade ilustrativas (USD)
N = 50_000
T = np.arange(1, 6)
B = 2.75 * 1.08 ** (T - 1)  # fluxo operacional, USD milhões no câmbio-base
TERM = np.array([0, 0, 0, 0, 1.0])  # valor residual 0,6 + capital de giro 0,4 no ano 5
INVEST = 10.0


def carregar_cambio(caminho: Path | None = None) -> np.ndarray:
    """Tabela A1: 23 anos × 3 países (moeda local por USD)."""
    caminho = caminho or RAIZ / "dados" / "cambio_anual_2000_2022.csv"
    with open(caminho, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    return np.array([[float(r["brl_por_usd"]), float(r["mxn_por_usd"]), float(r["inr_por_usd"])]
                     for r in linhas])


# ------------------------------------------------------------------ B.1 previsão
@dataclass
class Previsoes:
    erros: np.ndarray  # (3 países, 3 modelos, 12 anos-alvo): real − previsto
    mae: np.ndarray  # (3, 3) × 100
    rmse: np.ndarray  # (3, 3) × 100
    pesos: np.ndarray  # (3, 3) inverso do RMSE²


def _ar1(d: np.ndarray) -> tuple[float, float]:
    x, y = d[:-1], d[1:]
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def validar_previsoes(S: np.ndarray) -> Previsoes:
    y = np.log(S)
    erros = np.zeros((3, 3, 12))
    for c in range(3):
        for k, i in enumerate(range(11, 23)):
            treino = y[:i, c]
            d = np.diff(treino)
            a, b = _ar1(d)
            prev = (treino[-1], treino[-1] + d.mean(), treino[-1] + a + b * d[-1])
            erros[c, :, k] = y[i, c] - np.array(prev)
    mae = np.abs(erros).mean(axis=2) * 100
    rmse = np.sqrt((erros**2).mean(axis=2)) * 100
    inv = 1 / rmse**2
    return Previsoes(erros, mae, rmse, inv / inv.sum(axis=1, keepdims=True))


# ------------------------------------------------------------------ B.2 determinístico
def vpl(delta: float, r: float, operacional: float = 1.0, sobrecusto: float = 0.0,
        invest: float = INVEST) -> float:
    fluxo = (B * operacional + TERM) / np.exp(delta * T)
    return float(-invest * (1 + sobrecusto) + np.sum(fluxo / (1 + r) ** T))


def tir(delta: float, operacional: float = 1.0, sobrecusto: float = 0.0) -> float:
    return brentq(lambda r: vpl(delta, r, operacional, sobrecusto), -0.9, 1.0)


CENARIOS = {"Pessimista": (0.80, 0.12, 0.10), "Base": (1.00, 0.05, 0.0),
            "Otimista": (1.15, 0.01, 0.0)}


def deterministico() -> list[dict]:
    out = []
    for c, pais in enumerate(PAISES):
        for nome, (op, delta, sc) in CENARIOS.items():
            out.append({"pais": pais, "cenario": nome, "vpl": vpl(delta, TAXAS[c], op, sc),
                        "tir": tir(delta, op, sc)})
    return out


def depreciacao_equilibrio(c: int) -> float:
    return brentq(lambda d: vpl(d, TAXAS[c]), -0.5, 0.5)


# ------------------------------------------------------------------ B.3 e B.4 simulação
@dataclass
class Simulacao:
    O: np.ndarray  # multiplicador operacional (N,)
    sobrecusto: np.ndarray  # (N,)
    conv: dict[str, np.ndarray]  # modelo -> (3, N, 5) fatores S_t/S_0


def simular(S: np.ndarray, prev: Previsoes) -> Simulacao:
    d_hist = np.diff(np.log(S), axis=0)  # (22, 3)
    rng = np.random.default_rng(2023)
    idx = rng.integers(0, 22, size=(N, 5))
    O = rng.triangular(0.75, 1, 1.25, N)
    sobrecusto = rng.triangular(0, 0.03, 0.15, N)
    amostra = d_hist[idx]  # (N, 5, 3)
    hist = np.stack([np.exp(np.cumsum(amostra[:, :, c], axis=1)) for c in range(3)])
    zero = np.stack([np.exp(np.cumsum(amostra[:, :, c] - d_hist[:, c].mean(), axis=1))
                     for c in range(3)])

    rng2 = np.random.default_rng(202308)
    ens = []
    for c in range(3):
        d = d_hist[:, c]
        a, b = _ar1(d)
        rotulos = rng2.choice(3, size=N, p=prev.pesos[c])
        ridx = rng2.integers(0, 12, size=(N, 5))
        centr = prev.erros[c] - prev.erros[c].mean(axis=1, keepdims=True)  # (3, 12)
        anterior = np.full(N, d[-1])
        acum = np.zeros(N)
        fatores = np.zeros((N, 5))
        for t in range(5):
            media = np.where(rotulos == 0, 0.0, np.where(rotulos == 1, d.mean(), a + b * anterior))
            choque = media + centr[rotulos, ridx[:, t]]
            acum += choque
            fatores[:, t] = np.exp(acum)
            anterior = choque
        ens.append(fatores)
    return Simulacao(O, sobrecusto, {"Deriva histórica": hist, "Deriva zero": zero,
                                     "Ensemble de previsão": np.stack(ens)})


def receitas_descontadas(sim: Simulacao, modelo: str, c: int, h: float = 0.0) -> np.ndarray:
    """A: valor presente das entradas futuras por caminho (B.5/B.6)."""
    conv = sim.conv[modelo][c]
    fluxo = (B * sim.O[:, None] * (1 - 0.03 * h) * (h + (1 - h) / conv) + TERM / conv)
    return (fluxo / (1 + TAXAS[c]) ** T).sum(axis=1)


def resumo(v: np.ndarray) -> dict[str, float]:
    p05 = float(np.quantile(v, 0.05))
    return {"media": float(v.mean()), "p05": p05, "mediana": float(np.median(v)),
            "p95": float(np.quantile(v, 0.95)), "perda": float((v < 0).mean() * 100),
            "ltm5": float(v[v <= p05].mean())}


def distribuicao(sim: Simulacao, modelo: str, c: int, h: float = 0.0,
                 invest: float = INVEST) -> np.ndarray:
    return receitas_descontadas(sim, modelo, c, h) - invest * (1 + sim.sobrecusto)


# ------------------------------------------------------------------ B.5 e B.6 decisão
LIMITES = {"media_min": 0.0, "perda_max": 25.0, "ltm5_min": -3.0}


def grade_robusta(sim: Simulacao, c: int) -> list[dict]:
    out = []
    for h in np.round(np.arange(0, 1.0001, 0.05), 2):
        r = [resumo(distribuicao(sim, m, c, h)) for m in sim.conv]
        pior = {"media": min(x["media"] for x in r), "perda": max(x["perda"] for x in r),
                "ltm5": min(x["ltm5"] for x in r)}
        passa = (pior["media"] >= LIMITES["media_min"] and pior["perda"] <= LIMITES["perda_max"]
                 and pior["ltm5"] >= LIMITES["ltm5_min"])
        out.append({"h": float(h), **pior, "passa": passa})
    return out


def teto_capital(sim: Simulacao, c: int, h: float) -> tuple[float, str]:
    U = 1 + sim.sobrecusto
    tetos = []
    for m in sim.conv:
        A = receitas_descontadas(sim, m, c, h)
        tetos.append((A.mean() / U.mean(), f"{m} / média"))
        tetos.append((np.sort(A / U)[N // 4], f"{m} / probabilidade de perda"))

        def cauda(K: float, A: np.ndarray = A) -> float:
            return float(np.sort(A - K * U)[: N // 20].mean() + 3)

        tetos.append((brentq(cauda, 0, 25), f"{m} / média da cauda"))
    return min(tetos)
