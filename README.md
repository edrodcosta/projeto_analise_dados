# LusoEnergia — Análise Integral de Consumo Elétrico

Projeto final da unidade curricular de **Análise de Dados** (3.º ano, 1.º semestre — Licenciatura em Inteligência Artificial e Ciência de Dados, Universidade da Beira Interior).

## Sobre o Projeto

O trabalho percorre o pipeline completo de análise de dados sobre o dataset *Individual Household Electric Power Consumption* (UCI Machine Learning Repository), utilizando uma janela temporal personalizada de 18 meses (`2007-10-01` a `2009-04-01`, definida pela *seed* `109095`, correspondente à soma dos números de aluno `54397` e `54698`).

Os objetivos principais dividem-se em cinco frentes:
1. **Fundação e Qualidade de Dados:** Carregamento, tipagem temporal, validação de integridade, auditoria de valores em falta (lacunas curtas vs. longas) e análise estatística descritiva.
2. **Compreensão e Estrutura:** Caracterização da sazonalidade (diária, semanal e anual) e redução de dimensionalidade de perfis diários de 24 horas (PCA e t-SNE).
3. **Previsão (Antecipar):** Engenharia de variáveis sem fuga temporal (*data leakage*) e seleção comparada de variáveis (Filter, Wrapper e Embedded) com validação cruzada temporal (`TimeSeriesSplit`) para prever o consumo diário do dia seguinte.
4. **Monitorização em Tempo Real:** Processamento incremental em fluxo (*streaming*) com cálculo de estatísticas via algoritmo de Welford, média móvel exponencial (EWMA), deteção de *concept drift* (ADWIN) e deteção de anomalias por *z-score* deslizante.
5. **Pergunta Livre (Previsão por Sub-divisão):** Modelação preditiva multi-saída (Random Forest, XGBoost e MLP) para estimar o consumo horário desagregado nas três submedições (`Sub_metering_1`, `2` e `3`) a partir exclusivamente de variáveis de calendário.

---

## Como Usar

### 1. Instalação de Dependências

Recomenda-se a criação de um ambiente virtual Python (`3.12`) e a instalação das bibliotecas listadas em `requirements.txt`:

```bash
python -m venv venv
source venv/bin/activate  # No Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Ordem de Execução dos Scripts (Notebooks)

> **Nota importante:** O primeiro notebook procura automaticamente a raiz do projeto verificando a existência deste ficheiro `README.md` na hierarquia de diretorias. Certifica-te de que executas os notebooks dentro da pasta do projeto onde este `README.md` se encontra.

Executa os notebooks pela seguinte ordem sequencial:

1. **Preparação, Limpeza e Análise Exploratória (Parte I)** (`carregar_dados.ipynb`)
   * Descarrega o dataset bruto da UCI para `data/raw/household_power_consumption.csv` (caso ainda não exista).
   * Filtra a janela de 18 meses do grupo, valida os dados, analisa padrões de valores em falta (calendário e blocos horários) e aplica a imputação híbrida (vizinhança local para falhas curtas $\le 10$ min; média homóloga semanal para falhas longas).
   * Gera o ficheiro limpo em `data/processed/household_power_consumption_tratado.csv`, necessário para todos os notebooks seguintes, e apresenta o sumário estatístico.

2. **Visualização de Sazonalidade e Redução de Dimensão (Parte II)** (`vizualizacao_estrutura.ipynb`)
   * Lê `data/processed/household_power_consumption_tratado.csv`.
   * Gera os gráficos de padrão diário, semanal, evolução mensal e variação sazonal (*small multiples*).
   * Constrói a matriz de perfis diários (24 horas), aplica **PCA** (*scree plot* e projeções por estação/dia útil) e **t-SNE**.

3. **Engenharia de Variáveis e Previsão Diária (Parte III)** (`selecao_variaveis.ipynb`)
   * Lê `data/processed/household_power_consumption_tratado.csv` e agrega o consumo ao nível diário.
   * Constrói 16 variáveis candidatas (*lags*, médias móveis, rácios e calendário/feriados em França) sem fuga temporal.
   * Compara modelos de Regressão Linear com seleção de variáveis (**SelectKBest**, **RFE** e **LassoCV**) avaliados via `TimeSeriesSplit` (5 *folds*).

4. **Monitorização em Tempo Real e Deteção de Anomalias (Parte IV)** (`monitorizar.ipynb`)
   * Lê `data/processed/household_power_consumption_tratado.csv`.
   * Simula o processamento minuto a minuto (*streaming*), validando o algoritmo de **Welford** contra o cálculo em *batch*, juntamente com janela deslizante de 60 min e **EWMA**.
   * Aplica deteção de *drift* (**ADWIN** em blocos de 15 min) e alarmes de anomalias por *z-score* em janela móvel (120 min).

5. **Pergunta Livre — Previsão Horária por Sub-divisão** (`pergunta_livre.ipynb`)
   * Lê `data/processed/household_power_consumption_tratado.csv` e agrega as submedições ao nível horário (kWh).
   * Treina e compara **Random Forest**, **XGBoost** e **MLP** (com validação `TimeSeriesSplit`) para prever o consumo das 3 submedições usando apenas variáveis temporais e feriados.
  
Dashboard LusoEnergia

Painel interativo com quatro secções: visão geral e qualidade dos dados, padrões de consumo (sazonalidade e PCA), previsão do dia seguinte e monitorização do fluxo com alarmes.

Instalação

Dentro do ambiente virtual do projeto, depois de instalar ../requirements.txt:

bash
pip install -r dashboard/requirements.txt
Execução

A partir da pasta raiz do projeto (onde está o README.md principal e a pasta data/):

bash
streamlit run dashboard/app.py

O painel procura automaticamente data/processed/household_power_consumption_tratado.csv, gerado por carregar_dados.ipynb. Se o ficheiro não for encontrado, a barra lateral permite carregá-lo no browser.

Notas
O painel usa as mesmas definições do notebook de Parte III para as variáveis, as oito variáveis estáveis da seleção e o z-score em janela dos alarmes.
O teste do modelo usa uma única data de corte escolhida pelo utilizador, e não os cinco folds do TimeSeriesSplit. Os resultados do relatório são os dos folds.
Os alarmes ainda não foram validados com rótulos, por isso o painel mostra quantidade e não precisão.
