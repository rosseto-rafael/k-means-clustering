"""
Exemplo Simples de Uso do K-Means
==================================

Este arquivo demonstra o uso básico do algoritmo K-Means
de forma simples e direta.
"""

from kmeans import KMeans, generate_sample_data
import matplotlib.pyplot as plt
import numpy as np

# Configurar seed para reprodutibilidade
np.random.seed(42)

# 1. GERAR DADOS DE EXEMPLO
print("=" * 60)
print("EXEMPLO SIMPLES DO K-MEANS")
print("=" * 60)
print("\n1. Gerando dados de exemplo...")

# Gerar 200 pontos distribuídos em 3 clusters
X, true_labels = generate_sample_data(n_samples=200, n_clusters=3, random_state=42)
print(f"   > Dados gerados: {X.shape[0]} pontos em 2D")

# 2. CRIAR E TREINAR O MODELO
print("\n2. Treinando o modelo K-Means com k=3...")
print("-" * 60)

kmeans = KMeans(k=3, max_iterations=50, tolerance=1e-4)
kmeans.fit(X, verbose=True)

# 3. VISUALIZAR OS RESULTADOS
print("\n3. Gerando visualizações...")

# Visualizar clusters finais
print("   - Plotando clusters finais...")
kmeans.plot_clusters(X)

# Visualizar evolução
print("   - Plotando evolução do algoritmo...")
kmeans.plot_evolution(X)

# 4. INFORMAÇÕES ADICIONAIS
print("\n4. Informações do modelo:")
print(f"   - Número de iterações: {len(kmeans.history)}")
print(f"   - Inércia: {kmeans.calculate_inertia(X):.2f}")
print(f"   - Centroides finais:")
for i, centroid in enumerate(kmeans.centroids):
    print(f"     Cluster {i}: [{centroid[0]:.2f}, {centroid[1]:.2f}]")

# 5. FAZER PREDIÇÕES
print("\n5. Testando predições em novos pontos:")

novos_pontos = np.array([
    [0, 0],
    [5, 5],
    [-5, -5]
])

predicoes = kmeans.predict(novos_pontos)

for i, (ponto, cluster) in enumerate(zip(novos_pontos, predicoes)):
    print(f"   Ponto [{ponto[0]:>3}, {ponto[1]:>3}] -> Cluster {cluster}")

print("\n" + "=" * 60)
print("EXEMPLO CONCLUÍDO!")
print("=" * 60)

