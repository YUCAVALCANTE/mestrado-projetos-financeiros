"""Confere os números calculados contra as tabelas publicadas na dissertação."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fdr  # noqa: E402

S = fdr.carregar_cambio()
PREV = fdr.validar_previsoes(S)


@pytest.fixture(scope="module")
def sim() -> fdr.Simulacao:
    return fdr.simular(S, PREV)


def test_dados_tabela_a1() -> None:
    assert S.shape == (23, 3)
    assert S[0].tolist() == [1.8301, 9.4586, 44.9975]
    assert S[-1].tolist() == [5.1605, 20.1208, 78.5792]


def test_tabela_5_erros_de_previsao() -> None:
    mae = [[12.02, 10.94, 12.86], [5.80, 6.22, 6.80], [5.10, 4.05, 4.30]]
    rmse = [[15.17, 14.23, 15.55], [8.19, 7.48, 8.27], [6.09, 5.23, 5.77]]
    assert np.round(PREV.mae, 2).tolist() == mae
    assert np.round(PREV.rmse, 2).tolist() == rmse
    assert (PREV.rmse.argmin(axis=1) == 1).all()  # deriva vence nos três países


def test_tabela_6_pesos() -> None:
    esperado = [[32.4, 36.8, 30.8], [31.4, 37.7, 30.8], [28.8, 39.1, 32.1]]
    assert np.round(PREV.pesos * 100, 1).tolist() == esperado
    assert np.allclose(PREV.pesos.sum(axis=1), 1)


def test_tabelas_9_e_10_deterministico() -> None:
    vpls = [round(r["vpl"], 2) for r in fdr.deterministico()]
    assert vpls == [-4.58, -0.32, 2.44, -4.31, 0.11, 3.00, -4.38, -0.01, 2.84]
    tirs = {round(r["tir"] * 100, 2) for r in fdr.deterministico()}
    assert tirs == {-4.59, 13.30, 23.64}
    assert [round(fdr.depreciacao_equilibrio(c) * 100, 2) for c in range(3)] == [3.88, 5.36, 4.96]
    assert round(fdr.vpl(0.05, 0.13), 2) == 0.08


TABELA_11 = {
    (0, "Deriva histórica"): (-0.56, -3.93, -0.74, 3.42, 62.59, -4.53),
    (0, "Deriva zero"): (0.93, -2.98, 0.72, 5.60, 38.98, -3.66),
    (1, "Deriva histórica"): (0.06, -2.41, 0.02, 2.65, 49.40, -2.93),
    (1, "Deriva zero"): (1.21, -1.54, 1.17, 4.09, 24.83, -2.11),
    (2, "Deriva histórica"): (0.19, -2.00, 0.14, 2.57, 46.25, -2.43),
    (2, "Deriva zero"): (1.03, -1.32, 0.97, 3.61, 25.70, -1.78),
}


@pytest.mark.parametrize(("chave", "esperado"), TABELA_11.items())
def test_tabela_11_monte_carlo(sim: fdr.Simulacao, chave: tuple, esperado: tuple) -> None:
    r = fdr.resumo(fdr.distribuicao(sim, chave[1], chave[0]))
    obtido = tuple(round(r[k], 2) for k in ("media", "p05", "mediana", "p95", "perda", "ltm5"))
    assert obtido == esperado


def test_tabela_12_ensemble(sim: fdr.Simulacao) -> None:
    esperado = [(0.24, 50.55, -4.33), (0.41, 42.30, -2.88), (0.42, 39.26, -2.27)]
    for c, e in enumerate(esperado):
        r = fdr.resumo(fdr.distribuicao(sim, "Ensemble de previsão", c))
        assert (round(r["media"], 2), round(r["perda"], 2), round(r["ltm5"], 2)) == e


def test_tabela_14_nenhuma_configuracao_passa(sim: fdr.Simulacao) -> None:
    brasil = {round(g["h"], 2): g for g in fdr.grade_robusta(sim, 0)}
    assert round(brasil[1.0]["perda"], 1) == 42.9 and round(brasil[1.0]["ltm5"], 2) == -1.98
    for c in range(3):
        assert not any(g["passa"] for g in fdr.grade_robusta(sim, c))


def test_tabela_15_teto_de_capital(sim: fdr.Simulacao) -> None:
    esperado = {0: [7.94, 8.84, 9.45], 1: [9.04, 9.53, 9.89], 2: [9.25, 9.56, 9.80]}
    for c, tetos in esperado.items():
        obtido = [round(fdr.teto_capital(sim, c, h)[0], 2) for h in (0.0, 0.5, 1.0)]
        assert obtido == tetos
        assert "probabilidade de perda" in fdr.teto_capital(sim, c, 1.0)[1]
