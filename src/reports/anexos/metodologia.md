# Metodologia

## 1. Objetivo do Projeto

O projeto teve como objetivo desenvolver um modelo baseado em redes neurais recorrentes do tipo LSTM (Long Short-Term Memory) para realizar forecasting de estatísticas de desempenho de equipes da NBA durante a temporada regular 2025/2026.

As previsões foram realizadas para as equipes Boston Celtics e Denver Nuggets, utilizando como alvos principais:

- pontos (PTS);
- rebotes (REB);
- assistências (AST).

Além da modelagem preditiva com LSTM, o projeto também automatizou o processo de seleção de variáveis explicativas (features), utilizando:

- análise estatística baseada em p-value;
- análise de importância com Random Forest;
- construção de seis feature sets experimentais;
- benchmark comparativo dos conjuntos de features.

Também foram avaliadas janelas temporais de:

- 5 jogos;
- 10 jogos;
- 15 jogos;
- 20 jogos.

O objetivo principal da comparação entre as janelas temporais foi identificar quais configurações apresentavam maior capacidade preditiva para cada variável alvo.

---

## 2. Bases de Dados

O projeto utilizou duas bases de dados disponibilizadas para a atividade:

- `BaseA.csv`
- `BaseB.csv`

Os arquivos encontram-se em:

- `data/raw/BaseA.csv`
- `data/raw/BaseB.csv`

O carregamento das bases foi realizado através de:

- `src/data/loader.py`

Posteriormente, as bases foram integradas em:

- `src/data/merger.py`

A `BaseA.csv` foi definida como base principal, enquanto a `BaseB.csv` foi utilizada como fonte complementar de atributos estatísticos.

O processo de integração utilizou as colunas:

- `GAME_ID`;
- `TEAM_NAME`.

A estratégia adotada foi `LEFT JOIN`, preservando integralmente os registros da base principal.

---

## 3. Estrutura Arquitetural do Projeto

A arquitetura foi desenvolvida de forma modular, com separação entre:

- carregamento dos dados;
- integração das bases;
- pré-processamento;
- validação estrutural;
- engenharia de features;
- filtro de correlação;
- seleção estatística;
- importância por Random Forest;
- construção dos feature sets;
- benchmark experimental;
- treinamento LSTM;
- predição final;
- avaliação experimental;
- geração de visualizações;
- relatório executivo.

A execução principal da pipeline foi centralizada em:

- `main.py`

Essa estrutura facilitou:

- manutenção do código;
- rastreabilidade experimental;
- organização científica;
- reprodutibilidade;
- expansão futura do projeto.

---

## 4. Engenharia de Dados

A etapa de engenharia de dados foi implementada nos arquivos:

- `src/data/preprocessing.py`
- `src/data/validation.py`

Nessa etapa foram realizados:

- padronização dos nomes das colunas;
- conversão da variável `GAME_DATE` para formato datetime;
- ordenação cronológica das partidas;
- remoção de registros duplicados;
- tratamento de valores ausentes;
- reorganização dos índices;
- validação estrutural do dataset.

A ordenação temporal foi realizada utilizando:

- `TEAM_NAME`;
- `GAME_DATE`.

Esse processo foi fundamental para garantir consistência temporal nos experimentos de séries temporais utilizando LSTM.

Os valores ausentes numéricos foram tratados por substituição pela mediana da própria variável.

---

## 5. Engenharia de Features

A engenharia de features foi implementada em:

- `src/features/engineering.py`

Nessa etapa foram criadas variáveis derivadas para representar o comportamento histórico recente das equipes.

Foram criadas features como:

- `IS_HOME`;
- `DAYS_REST`;
- variáveis defasadas (`LAG1`);
- médias móveis;
- desvios móveis;
- features de momentum;
- features de eficiência;
- `WIN_STREAK`;
- `LOSS_STREAK`.

As médias móveis e desvios móveis foram construídos para janelas de:

- 5 jogos;
- 10 jogos;
- 15 jogos;
- 20 jogos.

Todas as features temporais foram construídas utilizando `shift(1)`, garantindo que apenas informações anteriores ao jogo alvo fossem utilizadas. Essa estratégia evitou vazamento temporal de dados futuros.

As médias móveis foram utilizadas como variáveis explicativas auxiliares e não como substituição direta dos alvos principais.

---

## 6. Filtro de Correlação

Após a engenharia de features, foi aplicado filtro de correlação utilizando:

- `src/features/correlation_filter.py`

O objetivo foi remover variáveis altamente correlacionadas, reduzindo redundância estatística e multicolinearidade.

O processo utilizou:

- matriz de correlação absoluta;
- análise do triângulo superior da matriz;
- threshold de correlação de `0.90`.

Quando duas variáveis apresentavam correlação absoluta superior ao limite estabelecido, uma delas era removida.

As variáveis removidas foram registradas em:

- `outputs/tables/correlation_removed_features.csv`

---

## 7. Seleção por p-value

A seleção estatística baseada em significância foi implementada em:

- `src/features/pvalue_selection.py`

Foi utilizado modelo OLS (Ordinary Least Squares) da biblioteca StatsModels para calcular os p-values das variáveis explicativas.

O objetivo foi identificar quais features apresentavam relação estatisticamente significativa com os alvos preditivos.

O critério utilizado foi:

- `p-value < 0.05`

Foram gerados resultados para:

- PTS;
- REB;
- AST.

As features selecionadas foram utilizadas posteriormente na construção dos feature sets.

---

## 8. Seleção por Random Forest

A seleção baseada em importância de variáveis foi implementada em:

- `src/features/random_forest_importance.py`

O algoritmo Random Forest foi utilizado para:

- ranquear variáveis;
- calcular importância relativa;
- identificar atributos mais relevantes;
- construir rankings preditivos;
- fornecer baseline auxiliar de avaliação temporal.

Parâmetros principais utilizados:

| Parâmetro | Valor |
|---|---:|
| `n_estimators` | 300 |
| `random_state` | 42 |
| `n_jobs` | -1 |
| `max_depth` | None |

Os rankings gerados foram salvos em:

- `outputs/tables/rf_feature_importance_pts.csv`
- `outputs/tables/rf_feature_importance_reb.csv`
- `outputs/tables/rf_feature_importance_ast.csv`

---

## 9. Construção dos Feature Sets

A construção dos conjuntos de features foi implementada em:

- `src/features/feature_sets.py`
- `src/features/feature_sets_summary.py`

Foram construídos seis conjuntos de features:

| Feature Set | Descrição |
|---|---|
| `pvalue` | features selecionadas pela significância estatística |
| `random_forest` | features com importância positiva no Random Forest |
| `intersection` | interseção entre p-value e Random Forest |
| `top_10_rf` | 10 features mais importantes do Random Forest |
| `top_20_rf` | 20 features mais importantes do Random Forest |
| `hybrid` | união entre p-value, Top 20 RF e features técnicas |

O conjunto `hybrid` foi utilizado nos experimentos finais com LSTM.

Os arquivos gerados foram:

- `outputs/tables/feature_sets_pts.csv`
- `outputs/tables/feature_sets_reb.csv`
- `outputs/tables/feature_sets_ast.csv`
- `outputs/tables/feature_sets_summary.csv`
- `outputs/tables/feature_sets_summary.md`

Essa etapa foi essencial para comparar diferentes estratégias de seleção de features de forma experimental, evitando escolha arbitrária das variáveis de entrada da LSTM.

---

## 10. Benchmark Experimental dos Feature Sets

O benchmark experimental foi implementado em:

- `src/features/feature_experiments.py`

Foram realizados experimentos comparativos entre os seis feature sets utilizando `RandomForestRegressor` como modelo auxiliar.

Os seis conjuntos avaliados foram:

- `pvalue`;
- `random_forest`;
- `intersection`;
- `top_10_rf`;
- `top_20_rf`;
- `hybrid`.

A divisão dos dados foi temporal:

| Conjunto | Proporção |
|---|---:|
| Treino | 80% inicial |
| Teste | 20% final |

As métricas calculadas foram:

- MAE;
- RMSE;
- MAPE;
- R²;
- mean_error;
- mean_over_prediction;
- mean_under_prediction.

Os resultados foram utilizados para justificar experimentalmente a escolha dos conjuntos utilizados posteriormente no treinamento da LSTM.

---

## 11. Sliding Windows

A geração das janelas temporais foi implementada em:

- `src/models/windowing.py`

As Sliding Windows transformaram os dados tabulares em sequências temporais tridimensionais compatíveis com redes LSTM.

Foram avaliadas janelas de:

- 5 jogos;
- 10 jogos;
- 15 jogos;
- 20 jogos.

As sequências foram organizadas no formato:

```python
(samples, timesteps, features)
```

Cada amostra foi construída com os jogos anteriores da equipe, e o alvo correspondeu ao jogo seguinte da sequência.

---

## 12. Arquitetura LSTM

A arquitetura baseada em Deep Learning foi implementada em:

- `src/models/lstm_model.py`

A rede foi composta por:

| Camada | Configuração |
|---|---|
| LSTM 1 | 64 neurônios, `return_sequences=True` |
| Dropout | 0.20 |
| LSTM 2 | 32 neurônios, `return_sequences=False` |
| Dropout | 0.20 |
| Dense | 16 neurônios, ReLU |
| Saída | 1 neurônio, linear |

Foram utilizadas técnicas de regularização e estabilidade:

- `Dropout(0.20)`;
- `recurrent_dropout=0.10`;
- `kernel_regularizer=l2(0.001)`;
- Adam Optimizer;
- `clipnorm=1.0`;
- EarlyStopping;
- ReduceLROnPlateau.

A função de perda utilizada foi:

- Mean Squared Error (MSE)

A métrica de acompanhamento foi:

- MAE

Essas estratégias tiveram como objetivo aumentar a capacidade de generalização do modelo e reduzir instabilidades durante o treinamento temporal.

---

## 13. Treinamento dos Modelos

O treinamento dos modelos foi implementado em:

- `src/models/lstm_trainer.py`

Foram treinados modelos separados para:

- PTS;
- REB;
- AST.

Cada target foi treinado com as janelas:

- 5;
- 10;
- 15;
- 20.

Total de experimentos:

```text
3 targets × 4 windows = 12 experimentos LSTM
```

O treinamento utilizou o feature set:

- `hybrid`

Os dados foram normalizados com:

- MinMaxScaler

A divisão temporal utilizada foi:

| Conjunto | Proporção |
|---|---:|
| Treino | 70% inicial |
| Validação | 15% intermediário |
| Teste | 15% final |

Parâmetros utilizados:

| Parâmetro | Valor |
|---|---:|
| epochs | 80 |
| batch_size | 32 |
| learning_rate | 0.001 |
| clipnorm | 1.0 |
| l2_value | 0.001 |

Embora o limite máximo tenha sido definido como 80 epochs, o número efetivo de épocas poderia ser menor devido ao EarlyStopping.

O sistema salvou:

- modelos treinados em `outputs/models/`;
- previsões em `outputs/predictions/`;
- resultados consolidados em `outputs/metrics/lstm_results.csv`.

---

## 14. Predição Final

O processo de inferência foi implementado em:

- `src/models/predictor.py`

Nessa etapa o sistema realizou:

- carregamento automático do melhor modelo baseado no menor RMSE;
- carregamento automático da melhor Sliding Window;
- utilização da última janela temporal real da equipe;
- execução das previsões da próxima partida;
- cálculo probabilístico utilizando RMSE;
- geração de interpretações quantitativas e executivas.

As previsões finais contemplaram:

- RF1: probabilidade de superar a própria média da temporada;
- RF2: probabilidade de superar thresholds fixos;
- RF3: previsão numérica de PTS, REB e AST.

Os resultados finais foram armazenados em:

- `outputs/metrics/final_predictions.csv`

---

## 15. Avaliação Experimental

A avaliação quantitativa foi implementada em:

- `src/models/evaluation.py`

Foram utilizadas métricas de regressão:

- RMSE;
- MAE;
- MAPE;
- R²;
- mean_error;
- mean_over_prediction;
- mean_under_prediction;
- intervalo de confiança.

Também foram utilizadas métricas classificatórias:

- Accuracy;
- F1-score;
- AUC;
- matriz de confusão.

As probabilidades interpretativas foram calculadas utilizando o RMSE como medida aproximada de dispersão preditiva.

As análises classificatórias utilizaram thresholds fixos definidos pela atividade:

- PTS ≥ 100;
- REB ≥ 30;
- AST ≥ 20.

Como equipes de alto desempenho frequentemente ultrapassam esses valores, algumas matrizes de confusão apresentaram concentração da classe positiva (“Sim”). Esse comportamento está associado à distribuição real dos dados diante dos thresholds definidos.

---

## 16. Visualizações

A geração das visualizações foi implementada em:

- `src/visualization/plots.py`

Os gráficos gerados incluíram:

- Real vs Previsto;
- Histograma dos Erros;
- Barra de Confiança;
- Matriz de Confusão.

As figuras foram armazenadas em:

- `outputs/figures/`

Os melhores modelos foram selecionados automaticamente com base no menor RMSE registrado em:

- `outputs/metrics/lstm_results.csv`

Antes da geração de novos gráficos, os arquivos `.png` antigos da pasta de figuras são removidos automaticamente para evitar duplicidade.

---

## 17. RF7 — Relatório Técnico Executivo

O RF7 teve como objetivo consolidar os principais resultados experimentais em formato executivo para gestores leigos em tecnologia e estatística.

Nessa etapa foram organizados:

- resultados numéricos;
- probabilidades;
- interpretações estratégicas;
- métricas de erro;
- alertas de risco estatístico;
- recomendações de uso da ferramenta.

O objetivo foi apresentar a solução como um produto de inteligência preditiva aplicável à tomada de decisão esportiva.

---

## 18. Reprodutibilidade

O projeto foi desenvolvido visando reprodutibilidade experimental.

Foram utilizados:

- ambiente virtual Python (`venv`);
- modularização do código;
- versionamento Git;
- separação dos datasets;
- armazenamento organizado de outputs;
- controle de dependências;
- seeds fixas.

As seeds foram configuradas para:

- Python;
- NumPy;
- TensorFlow.

Toda a execução experimental foi centralizada em:

- `main.py`

---

## 19. Mapeamento entre Etapas e Arquivos

| Etapa | Arquivo |
|---|---|
| Execução principal | `main.py` |
| Configurações globais | `src/config/settings.py` |
| Carregamento dos dados | `src/data/loader.py` |
| Integração das bases | `src/data/merger.py` |
| Pré-processamento | `src/data/preprocessing.py` |
| Validação estrutural | `src/data/validation.py` |
| Engenharia de features | `src/features/engineering.py` |
| Filtro de correlação | `src/features/correlation_filter.py` |
| Seleção por p-value | `src/features/pvalue_selection.py` |
| Random Forest Importance | `src/features/random_forest_importance.py` |
| Construção dos feature sets | `src/features/feature_sets.py` |
| Resumo dos feature sets | `src/features/feature_sets_summary.py` |
| Benchmark experimental | `src/features/feature_experiments.py` |
| Sliding Windows | `src/models/windowing.py` |
| Arquitetura LSTM | `src/models/lstm_model.py` |
| Treinamento da LSTM | `src/models/lstm_trainer.py` |
| Predição final | `src/models/predictor.py` |
| Avaliação experimental | `src/models/evaluation.py` |
| Visualizações | `src/visualization/plots.py` |
| Relatório executivo | `src/reports/` |

---

## 20. Considerações Metodológicas

O projeto foi estruturado utilizando abordagem híbrida entre métodos estatísticos tradicionais, Machine Learning e Deep Learning temporal.

As etapas de engenharia de features, seleção estatística, benchmark experimental, Sliding Windows e avaliação baseada em RMSE foram organizadas visando maximizar:

- robustez preditiva;
- estabilidade temporal;
- interpretabilidade dos resultados;
- reprodutibilidade científica;
- prevenção de vazamento temporal de dados.

A arquitetura final priorizou forecasting temporal da próxima partida utilizando exclusivamente informações históricas anteriores ao evento previsto.
