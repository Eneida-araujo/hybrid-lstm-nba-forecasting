# hybrid-lstm-nba-forecasting

Arquitetura híbrida baseada em LSTM para previsão de estatísticas da NBA utilizando séries temporais, engenharia de features, seleção híbrida de atributos, benchmark experimental e análise preditiva executiva.

---

## Visão Geral

Este projeto propõe uma pipeline experimental de forecasting esportivo para previsão de estatísticas de equipes da NBA na temporada regular 2025/2026.

O sistema combina:

- pré-processamento e validação estrutural dos dados;
- engenharia de features temporais com prevenção de data leakage;
- filtro de correlação para redução de multicolinearidade;
- seleção estatística por p-value;
- ranqueamento de importância por Random Forest;
- construção de seis feature sets experimentais;
- benchmark comparativo dos conjuntos de features;
- modelagem temporal com Sliding Windows;
- treinamento de modelos LSTM;
- seleção automática do melhor modelo com base no menor RMSE;
- predição final para RF1, RF2 e RF3;
- avaliação experimental;
- geração automática de gráficos para RF6;
- relatório executivo para gestores no RF7.

O framework prevê três indicadores principais de desempenho:

- Pontos (PTS);
- Rebotes (REB);
- Assistências (AST).

As equipes analisadas foram:

- Boston Celtics;
- Denver Nuggets.

---

## Objetivos da Pesquisa

O projeto foi organizado em requisitos funcionais (RF):

| RF | Descrição |
|---|---|
| RF1 | Prever se a equipe irá superar sua própria média da temporada |
| RF2 | Prever se a equipe irá superar thresholds fixos |
| RF3 | Prever os valores numéricos de PTS, REB e AST |
| RF4 | Apresentar métricas de erro, métricas classificatórias, matriz de confusão, erro para cima/baixo e intervalo de confiança |
| RF5 | Apresentar resultados interpretativos para RF1, RF2 e RF3 |
| RF6 | Gerar gráficos automatizados com os resultados obtidos |
| RF7 | Construir relatório técnico-executivo para gestores leigos em tecnologia e estatística |

---

## Thresholds Fixos Utilizados no RF2

Os thresholds utilizados seguem o enunciado da atividade:

| Métrica | Threshold |
|---|---:|
| PTS | 100 |
| REB | 30 |
| AST | 20 |

Esses thresholds foram mantidos conforme solicitado na atividade. Como equipes de alto desempenho frequentemente ultrapassam esses valores, algumas matrizes de confusão apresentaram forte concentração da classe positiva (“Sim”). Esse comportamento representa a distribuição real dos dados diante dos thresholds definidos e não uma falha de implementação.

---

## Arquitetura Geral da Pipeline

```text
Dataset
   ↓
Carregamento das bases
   ↓
Merge BaseA + BaseB
   ↓
Pré-processamento
   ↓
Validação estrutural
   ↓
Engenharia de Features
   ↓
Filtro de Correlação
   ↓
Seleção por p-value
   ↓
Random Forest Feature Importance
   ↓
Construção dos 6 Feature Sets
   ↓
Benchmark Experimental
   ↓
Sliding Windows
   ↓
Treinamento LSTM
   ↓
Seleção automática do melhor modelo por RMSE
   ↓
Predição Final
   ↓
Avaliação Experimental
   ↓
Visualizações
   ↓
Relatório Executivo
```

---

## Tecnologias Utilizadas

- Python 3.11+
- TensorFlow / Keras
- Scikit-learn
- StatsModels
- Pandas
- NumPy
- SciPy
- Matplotlib

---

## Dataset

O projeto utiliza duas bases de dados:

```text
data/raw/BaseA.csv
data/raw/BaseB.csv
```

A `BaseA.csv` foi utilizada como base principal.  
A `BaseB.csv` foi utilizada como base complementar.

As bases foram integradas por meio das colunas:

- `GAME_ID`;
- `TEAM_NAME`.

---

## Engenharia de Features

A etapa de engenharia de features foi implementada em:

```text
src/features/engineering.py
```

Foram criadas variáveis temporais e contextuais, incluindo:

- `IS_HOME`;
- `DAYS_REST`;
- variáveis defasadas (`LAG1`);
- médias móveis;
- desvios móveis;
- features de momentum;
- features de eficiência;
- sequências de vitórias e derrotas.

Todas as features temporais foram construídas utilizando `shift(1)`, garantindo que apenas informações anteriores ao jogo alvo fossem utilizadas. Essa estratégia foi essencial para evitar vazamento temporal de dados.

As médias móveis e desvios móveis foram calculados em janelas de:

- 5 jogos;
- 10 jogos;
- 15 jogos;
- 20 jogos.

---

## Filtro de Correlação

Após a engenharia de features, foi aplicado um filtro de correlação em:

```text
src/features/correlation_filter.py
```

O objetivo foi reduzir redundância estatística e multicolinearidade entre variáveis altamente correlacionadas.

Foi utilizado threshold de correlação absoluta:

```text
0.90
```

As features removidas foram salvas em:

```text
outputs/tables/correlation_removed_features.csv
```

---

## Seleção de Features

O projeto utilizou duas abordagens principais de seleção de features:

### 1. Seleção estatística por p-value

Implementada em:

```text
src/features/pvalue_selection.py
```

Utilizou regressão OLS para selecionar features estatisticamente significativas com:

```text
p-value < 0.05
```

### 2. Importância por Random Forest

Implementada em:

```text
src/features/random_forest_importance.py
```

Utilizou `RandomForestRegressor` para ranquear features pela importância preditiva.

Parâmetros principais:

| Parâmetro | Valor |
|---|---:|
| n_estimators | 300 |
| random_state | 42 |
| n_jobs | -1 |
| max_depth | None |

---

## Seis Feature Sets Experimentais

A construção dos conjuntos de features foi implementada em:

```text
src/features/feature_sets.py
```

Foram construídos seis feature sets:

| Feature Set | Descrição |
|---|---|
| `pvalue` | features selecionadas pela significância estatística |
| `random_forest` | features com importância positiva no Random Forest |
| `intersection` | interseção entre p-value e Random Forest |
| `top_10_rf` | 10 features mais importantes do Random Forest |
| `top_20_rf` | 20 features mais importantes do Random Forest |
| `hybrid` | união entre p-value, Top 20 RF e features técnicas |

O conjunto `hybrid` foi utilizado nos experimentos finais da LSTM.

Os arquivos gerados foram:

```text
outputs/tables/feature_sets_pts.csv
outputs/tables/feature_sets_reb.csv
outputs/tables/feature_sets_ast.csv
outputs/tables/feature_sets_summary.csv
outputs/tables/feature_sets_summary.md
```

---

## Benchmark Experimental

O benchmark experimental dos feature sets foi implementado em:

```text
src/features/feature_experiments.py
```

O objetivo foi comparar os seis conjuntos de features antes do treinamento final com LSTM.

O benchmark utilizou `RandomForestRegressor` como modelo auxiliar, com divisão temporal:

| Conjunto | Proporção |
|---|---:|
| Treino | 80% inicial |
| Teste | 20% final |

Métricas utilizadas:

- MAE;
- RMSE;
- MAPE;
- R²;
- mean_error;
- mean_over_prediction;
- mean_under_prediction.

---

## Sliding Windows

A geração das sequências temporais foi implementada em:

```text
src/models/windowing.py
```

Foram avaliadas janelas temporais de:

| Window Size |
|---:|
| 5 |
| 10 |
| 15 |
| 20 |

As sequências foram transformadas no formato tridimensional exigido pela LSTM:

```python
(samples, timesteps, features)
```

---

## Arquitetura LSTM

A arquitetura LSTM foi implementada em:

```text
src/models/lstm_model.py
```

Estrutura da rede:

| Camada | Configuração |
|---|---|
| LSTM 1 | 64 neurônios, `return_sequences=True` |
| Dropout | 0.20 |
| LSTM 2 | 32 neurônios, `return_sequences=False` |
| Dropout | 0.20 |
| Dense | 16 neurônios, ReLU |
| Saída | 1 neurônio, linear |

Técnicas utilizadas:

- `Dropout(0.20)`;
- `recurrent_dropout=0.10`;
- `kernel_regularizer=l2(0.001)`;
- otimizador Adam;
- `clipnorm=1.0`;
- função de perda MSE;
- métrica MAE;
- EarlyStopping;
- ReduceLROnPlateau.

---

## Treinamento

O treinamento foi implementado em:

```text
src/models/lstm_trainer.py
```

Foram treinados modelos separados para:

- PTS;
- REB;
- AST.

Cada target foi avaliado com as quatro janelas temporais:

- 5;
- 10;
- 15;
- 20.

Total de experimentos LSTM:

```text
3 targets × 4 windows = 12 experimentos
```

A divisão temporal utilizada foi:

| Conjunto | Proporção |
|---|---:|
| Treino | 70% inicial |
| Validação | 15% intermediário |
| Teste | 15% final |

Parâmetros principais:

| Parâmetro | Valor |
|---|---:|
| epochs | 80 |
| batch_size | 32 |
| learning_rate | 0.001 |
| clipnorm | 1.0 |
| l2_value | 0.001 |

Embora o limite máximo tenha sido definido como 80 epochs, o EarlyStopping poderia interromper o treinamento antes desse limite.

Os resultados consolidados foram salvos em:

```text
outputs/metrics/lstm_results.csv
```

Os modelos foram salvos em:

```text
outputs/models/
```

As previsões foram salvas em:

```text
outputs/predictions/
```

---

## Predição Final

A predição final foi implementada em:

```text
src/models/predictor.py
```

O módulo `NBAPredictor` gera previsões executivas para RF1, RF2 e RF3.

O sistema fornece:

- previsão numérica da próxima partida;
- comparação com a média histórica da equipe;
- comparação com thresholds fixos;
- probabilidade de superar cada referência;
- interpretação textual: baixa, moderada ou alta.

A melhor janela temporal é carregada automaticamente com base no menor RMSE registrado em:

```text
outputs/metrics/lstm_results.csv
```

As previsões finais foram salvas em:

```text
outputs/metrics/final_predictions.csv
```

---

## Avaliação Experimental

A avaliação foi implementada em:

```text
src/models/evaluation.py
```

Métricas de regressão:

- MAE;
- RMSE;
- MAPE;
- R²;
- mean_error;
- mean_over_prediction;
- mean_under_prediction;
- intervalo de confiança.

Métricas classificatórias:

- Accuracy;
- F1-score;
- AUC;
- matriz de confusão.

As probabilidades interpretativas foram calculadas utilizando o RMSE como medida aproximada de incerteza.

---

## Visualizações

A geração dos gráficos foi implementada em:

```text
src/visualization/plots.py
```

Visualizações geradas:

- Real vs Previsto;
- Histograma dos Erros;
- Barra de Confiança;
- Matriz de Confusão.

Os melhores modelos foram selecionados automaticamente com base no menor RMSE.

Os gráficos foram salvos em:

```text
outputs/figures/
```

Antes da geração de novos gráficos, os arquivos `.png` antigos são removidos automaticamente para evitar duplicidade.

---

## Estrutura do Projeto

```text
hybrid-lstm-nba-forecasting/
│
├── data/
│   └── raw/
│
├── outputs/
│   ├── figures/
│   ├── metrics/
│   ├── models/
│   ├── predictions/
│   └── tables/
│
├── src/
│   ├── config/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── reports/
│   ├── utils/
│   └── visualization/
│
├── main.py
├── requirements.txt
├── README.md
└── metodologia.md
```

Observação: a pasta `report/` na raiz do projeto deve ser removida, pois a estrutura correta utiliza `src/reports/`.

---

## Reprodutibilidade

Foram utilizadas seeds fixas para aumentar a reprodutibilidade experimental:

- Python;
- NumPy;
- TensorFlow.

A execução completa do projeto ocorre com:

```bash
python main.py
```

---

## Como Executar

### 1. Clonar o repositório

```bash
git clone https://github.com/Eneida-araujo/hybrid-lstm-nba-forecasting.git
```

### 2. Acessar a pasta do projeto

```bash
cd hybrid-lstm-nba-forecasting
```

### 3. Criar ambiente virtual

```bash
python -m venv venv
```

### 4. Ativar ambiente virtual

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

### 5. Instalar dependências

```bash
pip install -r requirements.txt
```

### 6. Executar pipeline

```bash
python main.py
```

---

## Autores

**Eneida Glauce de Araújo Medeiros**  
**Kenneth Yan Santana Oliveira**

---

## Licença

Projeto desenvolvido para fins acadêmicos e de pesquisa.
