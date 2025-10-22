# K-Means - Implementação Didática

Uma implementação educacional e visual do algoritmo K-Means em Python puro.

## 📚 O que é K-Means?

K-Means é um algoritmo de aprendizado não supervisionado que agrupa dados em K clusters baseado na distância euclidiana. É amplamente usado para:
- Segmentação de clientes
- Compressão de imagens
- Análise de dados
- Detecção de padrões

## 🎯 Características desta Implementação

- ✅ **Implementação do Zero**: Algoritmo completo sem uso de bibliotecas de ML
- 📊 **Visualização Interativa**: Gráficos mostrando a evolução do algoritmo
- 📖 **Código Didático**: Comentários detalhados explicando cada passo
- 🔍 **Método do Cotovelo**: Ferramenta para encontrar o K ideal
- 🎨 **Múltiplas Visualizações**: Clusters, evolução, predições

## 📁 Estrutura do Projeto

```
k-means/
├── kmeans.py                    # Implementação completa do K-Means
├── exemplo_simples.py           # Exemplo básico de uso
├── comparacao_k.py              # Comparação de diferentes valores de K
├── exemplo_dados_proprios.py    # Como usar com seus próprios dados
├── teoria_kmeans.md             # Explicação teórica detalhada
├── requirements.txt             # Dependências do projeto
└── README.md                    # Este arquivo
```

## 🚀 Como Usar

### 1. Instalar Dependências

```bash
pip install -r requirements.txt
```

### 2. Executar os Exemplos

#### Exemplo 1: Demonstração Simples
```bash
python exemplo_simples.py
```
Um exemplo básico mostrando o uso essencial do K-Means.

#### Exemplo 2: Demonstração Completa
```bash
python kmeans.py
```
Demonstração completa incluindo:
- Geração de dados sintéticos
- Método do cotovelo para encontrar K ideal
- Visualização da evolução do algoritmo
- Predições em novos pontos

#### Exemplo 3: Comparação de K
```bash
python comparacao_k.py
```
Compara visualmente diferentes valores de K no mesmo dataset.

#### Exemplo 4: Dados Próprios
```bash
python exemplo_dados_proprios.py
```
Tutorial completo mostrando como usar o K-Means com seus próprios dados,
incluindo normalização, análise e salvamento de resultados.

### 3. Usar em Seu Próprio Código

```python
from kmeans import KMeans
import numpy as np

# Seus dados (n_samples, n_features)
X = np.random.randn(100, 2)

# Criar e treinar o modelo
kmeans = KMeans(k=3, max_iterations=100)
kmeans.fit(X)

# Visualizar resultados
kmeans.plot_clusters(X)
kmeans.plot_evolution(X)

# Fazer predições
new_data = np.array([[1, 2], [3, 4]])
predictions = kmeans.predict(new_data)
```

## 📊 Funcionalidades

### Classe KMeans

**Parâmetros:**
- `k`: Número de clusters (default=3)
- `max_iterations`: Máximo de iterações (default=100)
- `tolerance`: Critério de parada (default=1e-4)

**Métodos:**
- `fit(X)`: Treina o modelo
- `predict(X)`: Prediz clusters para novos dados
- `plot_clusters(X)`: Visualiza os clusters
- `plot_evolution(X)`: Mostra a evolução do algoritmo
- `calculate_inertia(X)`: Calcula a inércia (qualidade do clustering)

### Funções Auxiliares

- `find_optimal_k(X, k_range)`: Usa o método do cotovelo para encontrar K ideal
- `plot_elbow_curve(k_values, inertias)`: Plota a curva do cotovelo
- `generate_sample_data()`: Gera dados sintéticos para testes

## 🧮 Como Funciona o Algoritmo

1. **Inicialização**: Seleciona K pontos aleatórios como centroides iniciais
2. **Atribuição**: Cada ponto é atribuído ao centroide mais próximo
3. **Atualização**: Recalcula os centroides como a média dos pontos de cada cluster
4. **Convergência**: Repete passos 2-3 até que os centroides parem de se mover significativamente

## 📈 Método do Cotovelo

O método do cotovelo ajuda a encontrar o número ideal de clusters observando como a inércia (soma das distâncias quadradas) diminui com o aumento de K. O "cotovelo" na curva indica o K ideal.

## 🎨 Visualizações

A implementação gera três tipos de visualizações:

1. **Clusters Finais**: Mostra o resultado final do agrupamento
2. **Evolução**: Grade mostrando como os clusters evoluem ao longo das iterações
3. **Curva do Cotovelo**: Ajuda a determinar o número ideal de clusters

## 🔬 Exemplo de Uso Avançado

```python
from kmeans import KMeans, find_optimal_k, plot_elbow_curve
import numpy as np

# Carregar seus dados
X = np.loadtxt('seus_dados.csv', delimiter=',')

# Encontrar K ideal
k_values, inertias = find_optimal_k(X, range(2, 10), n_runs=10)
plot_elbow_curve(k_values, inertias)

# Treinar com K ideal (exemplo: k=5)
kmeans = KMeans(k=5, max_iterations=200, tolerance=1e-5)
kmeans.fit(X, verbose=True)

# Análise dos resultados
print(f"Inércia final: {kmeans.calculate_inertia(X)}")
print(f"Centroides:\n{kmeans.centroids}")

# Salvar rótulos
np.savetxt('clusters.csv', kmeans.labels, fmt='%d')
```

## 📝 Notas

- O algoritmo funciona melhor com dados normalizados
- K-Means assume clusters esféricos e de tamanho similar
- Diferentes inicializações podem levar a resultados diferentes
- A visualização completa está disponível apenas para dados 2D

## 🎓 Conceitos Aprendidos

- Algoritmos de clustering não supervisionado
- Distância euclidiana
- Convergência iterativa
- Método do cotovelo
- Visualização de dados multidimensionais

## 📄 Licença

Este código é de uso livre para fins educacionais.

