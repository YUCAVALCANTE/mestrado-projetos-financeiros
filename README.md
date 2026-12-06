# Análise crítica de projetos financeiros em mercados emergentes

**Dissertação do Mestrado em Gestão de Projetos · Universidad Isabel I (Espanha) · 2023**
**Nota 10 · média do curso 9,66**

[![Reprodução](https://github.com/YUCAVALCANTE/mestrado-projetos-financeiros/actions/workflows/reproducao.yml/badge.svg)](https://github.com/YUCAVALCANTE/mestrado-projetos-financeiros/actions/workflows/reproducao.yml)

Título original: *Critical Analysis of Financial Projects: From Quantitative Mathematics and
Predictive Models to Economic Understanding, Exploring Risks and Returns in Emerging Markets.*

**Página do projeto:** [yucavalcante.com/mestrado-projetos-financeiros](https://yucavalcante.com/mestrado-projetos-financeiros/)
· **Dissertação (PDF, em inglês, revisado em 2026):** [`dissertacao/`](dissertacao/dissertacao-mestrado-gestao-de-projetos.pdf)

---

## A pergunta

Um projeto pode ter VPL positivo no cenário base e, ainda assim, perder dinheiro na maioria dos
futuros plausíveis. Em mercados emergentes, boa parte desse risco vem do câmbio: o fluxo de caixa é
gerado em moeda local, mas o investidor mede o retorno em dólar.

> Como combinar matemática financeira, modelos de previsão avaliados fora da amostra e
> interpretação econômica num critério transparente para aprovar (ou não) projetos em mercados
> emergentes?

## O que a dissertação faz

| Etapa | O que foi feito | Resultado |
|---|---|---|
| 1. Dados | Câmbio anual médio de **Brasil, México e Índia, 2000–2022** (Federal Reserve, G.5A) | 23 anos e 22 variações por país |
| 2. Previsão | Ingênuo × deriva × AR(1), janela expansiva, 12 anos de teste (2011–2022) | **A deriva tem o menor erro nos três países**; o modelo mais complexo não vence |
| 3. Avaliação | Projeto hipotético de USD 10 mi, 5 anos, fluxo descontado em dólar | Base: VPL de −0,32 (Brasil), +0,11 (México), −0,01 (Índia) |
| 4. Risco | **50 mil caminhos de Monte Carlo** com reamostragem histórica, deriva zero e ensemble de previsão | Probabilidade de VPL negativo de **46% a 63%** com deriva histórica |
| 5. Decisão | **Forecast-to-Decision Robustness (FDR)**: o vínculo do fluxo ao dólar vira variável de projeto | Nenhuma das 21 configurações passa na política de risco em nenhum país |
| 6. Desenho inverso | Fronteira de capital: quanto investir para passar | Com 100% de vínculo ao dólar: até USD 9,45 mi (Brasil), 9,89 (México), 9,80 (Índia) |
| 7. Governança | Portões de decisão (G0–G5) e gatilhos de monitoramento | Aprovação condicionada à viabilidade da mitigação |

A contribuição principal é o **FDR**: em vez de escolher uma previsão e tratá-la como certa, o
projeto precisa passar, ao mesmo tempo, em três representações de câmbio (deriva histórica,
deriva zero e ensemble ponderado pelo erro) e em três limites fixados antes de ver os resultados:
média do VPL ≥ 0, probabilidade de perda ≤ 25% e média dos 5% piores caminhos ≥ −USD 3 mi. Se
nenhuma configuração passa, a resposta é **redesenhar ou adiar**, nunca afrouxar os limites.

## Reprodução

Os números da dissertação são reproduzidos aqui **exatamente**, tabela por tabela, a partir do
Apêndice A (dados) e do Apêndice B (especificação computacional, com sementes aleatórias 2023 e
202308). Os testes conferem cada valor publicado.

```bash
pip install -r requirements.txt
python reproduzir.py      # gera resultados/*.csv e docs/img/*.png (~1 min)
pytest -q                 # 13 testes contra as Tabelas 5, 6, 9, 10, 11, 12, 14 e 15
```

| Tabela da dissertação | Arquivo |
|---|---|
| 4 · estatísticas do câmbio | `resultados/t4_estatisticas_cambio.csv` |
| 5 e 6 · erros de previsão e pesos | `resultados/t5_t6_previsao.csv` |
| 9 · cenários determinísticos | `resultados/t9_deterministico.csv` |
| 10 · depreciação de equilíbrio | `resultados/t10_equilibrio.csv` |
| 11 e 12 · Monte Carlo | `resultados/t11_t12_monte_carlo.csv` |
| 13 · estresse estrutural | `resultados/t13_estresse.csv` |
| 14 · fronteira de exposição | `resultados/t14_fronteira_exposicao.csv` |
| 15 · teto de capital | `resultados/t15_teto_capital.csv` |

## Estrutura

```
dados/          câmbio anual 2000–2022 (Tabela A1)
src/fdr/        previsão, avaliação, simulação e regra de decisão (Apêndice B)
reproduzir.py   gera todas as tabelas e figuras
tests/          confere os valores publicados
resultados/     tabelas em CSV
docs/           página do projeto (GitHub Pages)
dissertacao/    texto completo em PDF
```

## Limites

O projeto avaliado é hipotético e controlado: serve para isolar o efeito do câmbio, não para
recomendar investimento no Brasil, no México ou na Índia. A amostra anual é pequena (22 variações),
a reamostragem por ano não preserva crises prolongadas, as taxas mínimas de atratividade são
ilustrativas e o custo de 3% do vínculo ao dólar é estilizado. Os limites de risco são escolhas de
política, não tolerâncias estimadas.

## Citação

> CAVALCANTE, Yury. *Critical Analysis of Financial Projects: From Quantitative Mathematics and
> Predictive Models to Economic Understanding, Exploring Risks and Returns in Emerging Markets.*
> Dissertação (Mestrado em Gestão de Projetos), Universidad Isabel I, 2023.

Código sob licença MIT. Texto da dissertação © Yury Cavalcante.

---

*English:* master's dissertation (Project Management, Universidad Isabel I, 2023; grade 10/10).
It compares exchange-rate forecasts for Brazil, Mexico and India, values a controlled five-year
project with 50,000 Monte Carlo paths and proposes the Forecast-to-Decision Robustness framework,
which treats currency exposure as a design variable under explicit downside limits. Every table is
reproduced exactly by `reproduzir.py` and checked by the tests.
