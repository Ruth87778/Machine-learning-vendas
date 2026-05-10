import pandas as pd
import matplotlib.pyplot as plt
import sklearn as sk
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv('dados_vendas.csv')

x = df[['Investimentos']]
y = df[['Vendas']]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

modelo = LinearRegression()
modelo.fit(x_train, y_train)
pred = modelo.predict(x_test)

def prev(invest):
    r = round(modelo.predict([[invest]])[0][0])
    print(f'Número de vendas estimadas: {r}.')

print('[!] Previsão de Vendas [!]')
print('Ao realizar um investimento em marketing,')
print('gostaria de saber qual seria a estimativa de vendas.\n')

while True:

    print('[1] Visualizar gráfico de previsão')
    print('[2] Realizar teste de previsão')
    print('[3] Sair do programa')

    opt = int(input('Digite a opção desejada: '))

    if opt == 1:

        plt.figure(figsize=(10, 6))

        plt.scatter(x_test, y_test, color="red", label='Valores Reais')

        plt.plot(x_test, pred, color='blue', label='Previsão')

        plt.title('Previsão de Vendas com Base nos Investimentos')
        plt.xlabel('Investimento ($)')
        plt.ylabel('Número de Vendas')

        plt.legend()
        plt.grid()

        plt.show()

    elif opt == 2:

        invest = float(input("Digite o valor do investimento: "))
        prev(invest)

    elif opt == 3:

        print('Programa encerrado!')
        break

    else:

        print('Opção inválida! Tente novamente!')