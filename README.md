# Projeto 3: Previsão de Preços de Imóveis (Regressão Linear)

Este é o terceiro projeto na minha jornada de fundamentos de IA/ML, focado em resolver um problema de **Regressão**. Ao contrário da classificação (prever uma categoria), o objetivo aqui é prever um valor numérico contínuo: o preço de venda de um imóvel.

## O Que Ele Faz

O script utiliza o dataset "USA Housing" para treinar um modelo de **Regressão Linear**. O modelo aprende a relação matemática entre as características de um imóvel (como renda média da área, idade da casa, número de quartos) e o seu preço final.

O modelo treinado alcançou um **Erro Médio Absoluto (MAE) de aproximadamente $80,879**, o que é um resultado robusto, considerando que os preços dos imóveis no dataset estão na casa dos $1.2M - $1.3M.

## Fluxo de Trabalho e Tecnologias

Este projeto solidifica o pipeline de Machine Learning, adaptando-o para um problema de regressão:

1.  **Carregamento de Dados:** Uso da biblioteca `pandas` para carregar o `USA_Housing.csv`.
2.  **Preparação dos Dados:** Seleção das colunas numéricas (`features`) para `X` e definição da coluna `Price` como nosso alvo (`y`).
3.  **Divisão de Treino e Teste:** Uso do `train_test_split` da `scikit-learn` (80% para treino, 20% para teste).
4.  **Treinamento do Modelo:** Utilização do `LinearRegression` da `scikit-learn`, um dos modelos de regressão mais fundamentais.
5.  **Avaliação do Modelo:**
    * Em vez de "Acurácia", medimos o erro.
    * Usamos o `mean_absolute_error` (MAE) para entender, em média, "o quanto" o modelo erra nas suas previsões de preço.
6.  **Visualização:** Pela primeira vez, usamos `matplotlib` para criar um gráfico de dispersão (scatter plot) comparando os "Preços Reais" vs. os "Preços Previstos". A proximidade dos pontos a uma linha diagonal perfeita valida visualmente a qualidade do modelo.

## Tecnologias Utilizadas

* **Python 3**
* **Pandas**: Para carregamento e manipulação dos dados.
* **Scikit-learn (sklearn)**: Para:
    * `train_test_split` (divisão dos dados)
    * `LinearRegression` (o modelo de Machine Learning)
    * `mean_absolute_error` (métrica de avaliação)
* **Matplotlib**: Para a visualização dos resultados (gráfico).

## Como Executar

### 1. Pré-requisitos

Certifique-se de ter as bibliotecas instaladas (numa máquina nova, isso foi feito após a instalação do Python):

```bash
pip install pandas scikit-learn matplotlib
```

### 2. Dataset

Este script assume que o ficheiro `USA_Housing.csv` (obtido do Kaggle) está na **mesma pasta** do script.

### 3. Execução

Abra um terminal na pasta do projeto e execute:

```bash
python house_price_prediction.py
```

### Resultado da Execução

O script irá treinar o modelo, imprimir o MAE e, o mais importante, **abrir uma janela com um gráfico**.

```
Bibliotecas importadas.
Dataset carregado. 5000 imóveis.
Dados divididos em treino e teste.
Iniciando treinamento do modelo...
Modelo treinado!
Avaliando o modelo...
Erro Médio Absoluto (MAE): $80,879.10
Isso significa que, em média, as previsões de preço do modelo erram por cerca de $80,879.
Gerando gráfico de visualização... Feche a janela do gráfico para finalizar.

--- Testando o modelo com um novo imóvel ---
...
Previsão do modelo: $1,308,587.93
Preço Real do imóvel: $1,339,096.08
```

