"""
Comparação de Diferentes Valores de K
======================================

Este exemplo mostra como diferentes valores de K afetam o agrupamento
dos mesmos dados, ajudando a entender a importância de escolher K adequadamente.
"""

from kmeans import KMeans, generate_sample_data, find_optimal_k, plot_elbow_curve
import numpy as np
import matplotlib.pyplot as plt

# Configurar seed
np.random.seed(42)

print("=" * 70)
print("COMPARAÇÃO DE DIFERENTES VALORES DE K")
print("=" * 70)

# Gerar dados com 4 clusters verdadeiros
print("\nGerando dados com 4 clusters naturais...")
X, true_labels = generate_sample_data(n_samples=300, n_clusters=4, random_state=42)
print(f"Dataset: {X.shape[0]} amostras")

# Testar diferentes valores de K
k_valores = [2, 3, 4, 5, 6]
resultados = []

print("\nTreinando K-Means para diferentes valores de K...")
print("-" * 70)

for k in k_valores:
    print(f"\nK = {k}:")
    kmeans = KMeans(k=k, max_iterations=100, tolerance=1e-4)
    kmeans.fit(X, verbose=False)
    inertia = kmeans.calculate_inertia(X)
    print(f"  Iteracoes: {len(kmeans.history)}")
    print(f"  Inercia: {inertia:.2f}")
    resultados.append({
        'k': k,
        'kmeans': kmeans,
        'inertia': inertia
    })

# Visualizar todos os resultados em uma grade
print("\nVisualizando resultados...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

# Plotar dados originais
ax = axes[0]
colors_true = plt.cm.rainbow(np.linspace(0, 1, 4))
for i in range(4):
    cluster_points = X[true_labels == i]
    ax.scatter(cluster_points[:, 0], cluster_points[:, 1],
              c=[colors_true[i]], alpha=0.6, s=50,
              edgecolors='black', linewidth=0.5)
ax.set_title('Dados Originais (4 clusters verdadeiros)', 
            fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')

# Plotar resultados para cada K
for idx, resultado in enumerate(resultados):
    ax = axes[idx + 1]
    k = resultado['k']
    kmeans = resultado['kmeans']
    inertia = resultado['inertia']
    
    colors = plt.cm.rainbow(np.linspace(0, 1, k))
    
    # Plotar pontos
    for i in range(k):
        cluster_points = X[kmeans.labels == i]
        ax.scatter(cluster_points[:, 0], cluster_points[:, 1],
                  c=[colors[i]], alpha=0.6, s=50,
                  edgecolors='black', linewidth=0.5)
    
    # Plotar centroides
    ax.scatter(kmeans.centroids[:, 0], kmeans.centroids[:, 1],
              c='black', marker='X', s=300,
              edgecolors='white', linewidth=2)
    
    ax.set_title(f'K = {k} (Inercia = {inertia:.0f}, {len(kmeans.history)} iter)',
                fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')

plt.suptitle('Comparacao de Diferentes Valores de K', 
            fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.show()

# Método do cotovelo
print("\n" + "=" * 70)
print("METODO DO COTOVELO")
print("=" * 70)
k_range, inertias = find_optimal_k(X, range(2, 10), n_runs=3)
plot_elbow_curve(k_range, inertias)

# Análise
print("\n" + "=" * 70)
print("ANALISE DOS RESULTADOS")
print("=" * 70)
print("\nObservacoes:")
print("1. K muito pequeno (K=2, K=3):")
print("   - Agrupa clusters naturais juntos")
print("   - Alta inercia (pontos longe dos centroides)")
print("   - Subajustado (underfitting)")

print("\n2. K ideal (K=4):")
print("   - Corresponde aos clusters naturais dos dados")
print("   - Boa reducao na inercia")
print("   - Melhor balanco entre simplicidade e precisao")

print("\n3. K muito grande (K=5, K=6):")
print("   - Divide clusters naturais artificialmente")
print("   - Inercia continua caindo, mas marginalmente")
print("   - Sobreajustado (overfitting)")
print("   - Adiciona complexidade sem ganho real")

print("\n4. Como identificar o K ideal:")
print("   - Metodo do cotovelo: procure o 'cotovelo' na curva")
print("   - Conhecimento do dominio: quantos grupos fazem sentido?")
print("   - Metricas adicionais: Silhouette Score, etc.")

print("\n" + "=" * 70)
print("DEMONSTRACAO CONCLUIDA!")
print("=" * 70)

