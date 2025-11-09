# house_price_prediction.py

# --- Passo 1: Importar as Bibliotecas ---
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

print("Bibliotecas importadas.")

# --- Passo 2: Carregar os Dados ---
try:
    df = pd.read_csv("USA_Housing.csv")
    print(f"Dataset carregado. {len(df)} imóveis.")
except FileNotFoundError:
    print("Erro: Arquivo 'USA_Housing.csv' não encontrado.")
    print("Por favor, baixe-o do Kaggle e salve na mesma pasta do script.")
    exit()

# --- Passo 3: Preparar os Dados (X e y) ---
features = [
    'Avg. Area Income', 
    'Avg. Area House Age', 
    'Avg. Area Number of Rooms',
    'Avg. Area Number of Bedrooms', 
    'Area Population'
]
X = df[features]
y = df['Price']

# --- Passo 4: Dividir em Treino e Teste ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Dados divididos em treino e teste.")

# --- Passo 5: Treinar o Modelo ---
model = LinearRegression()
print("Iniciando treinamento do modelo...")
model.fit(X_train, y_train)
print("Modelo treinado!")

# --- Passo 6: Avaliar o Modelo ---
print("Avaliando o modelo...")
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

# Usamos :.2f para formatar como moeda e :.0f para número redondo
print(f"Erro Médio Absoluto (MAE): ${mae:,.2f}")
print(f"Isso significa que, em média, as previsões de preço do modelo erram por cerca de ${mae:,.0f}.")

# --- Passo 7: Visualizar os Resultados ---
print("Gerando gráfico de visualização... Feche a janela do gráfico para finalizar.")
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred)
plt.xlabel("Preço Real")
plt.ylabel("Preço Previsto")
plt.title("Preço Real vs. Preço Previsto")

# Adiciona uma linha vermelha de "previsão perfeita" para comparação
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', lw=2)
plt.show() # <-- Isso abre a janela do gráfico

# --- Passo 8: Testar na Prática! ---
print("\n--- Testando o modelo com um novo imóvel ---")

# Vamos pegar o primeiro imóvel dos nossos dados de teste (X_test) para simular.
casa_nova = X_test.iloc[0].values
preco_real_casa_nova = y_test.iloc[0]

previsao = model.predict([casa_nova])

print(f"Características da casa: {casa_nova}")
print(f"Previsão do modelo: ${previsao[0]:,.2f}")
print(f"Preço Real do imóvel: ${preco_real_casa_nova:,.2f}")