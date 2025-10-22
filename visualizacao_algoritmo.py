"""
Visualização Didática do Algoritmo K-Means
==========================================

Este script cria uma animação mostrando cada passo do algoritmo
de forma clara e educacional.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from kmeans import KMeans, generate_sample_data

# Configurar
np.random.seed(42)

print("=" * 70)
print("VISUALIZACAO DIDATICA DO ALGORITMO K-MEANS")
print("=" * 70)

# Gerar dados simples
print("\nGerando dados de exemplo...")
X, _ = generate_sample_data(n_samples=100, n_clusters=3, random_state=42)

# Treinar
print("Treinando K-Means...")
kmeans = KMeans(k=3, max_iterations=20, tolerance=1e-4)
kmeans.fit(X, verbose=False)

# Criar visualização com as primeiras 6 iterações
fig = plt.figure(figsize=(20, 14))

# Informações do algoritmo
info_text = """
ALGORITMO K-MEANS - PASSOS

1. INICIALIZACAO
   Escolher K centroides aleatoriamente

2. ATRIBUICAO
   Atribuir cada ponto ao centroide mais proximo

3. ATUALIZACAO
   Recalcular centroides como media dos pontos

4. CONVERGENCIA
   Repetir passos 2-3 ate convergir
"""

# Adicionar texto explicativo
ax_text = plt.subplot(3, 4, 1)
ax_text.text(0.1, 0.5, info_text, fontsize=11, family='monospace',
            verticalalignment='center')
ax_text.axis('off')

# Adicionar legenda
ax_legend = plt.subplot(3, 4, 2)
colors = plt.cm.rainbow(np.linspace(0, 1, 3))
for i in range(3):
    ax_legend.scatter([], [], c=[colors[i]], s=100, label=f'Cluster {i}', alpha=0.6)
ax_legend.scatter([], [], c='black', marker='X', s=300, label='Centroide')
ax_legend.scatter([], [], c='gray', s=100, label='Nao atribuido', alpha=0.3)
ax_legend.legend(loc='center', fontsize=12, frameon=True)
ax_legend.set_xlim(0, 1)
ax_legend.set_ylim(0, 1)
ax_legend.axis('off')

# Plotar iterações
num_iterations = min(10, len(kmeans.history))
for idx in range(num_iterations):
    ax = plt.subplot(3, 4, idx + 3)
    
    iteration_data = kmeans.history[idx]
    centroids = iteration_data['centroids']
    labels = iteration_data['labels']
    
    # Plotar pontos
    for i in range(3):
        cluster_points = X[labels == i]
        ax.scatter(cluster_points[:, 0], cluster_points[:, 1],
                  c=[colors[i]], s=50, alpha=0.6,
                  edgecolors='black', linewidth=0.5)
    
    # Plotar centroides
    ax.scatter(centroids[:, 0], centroids[:, 1],
              c='black', marker='X', s=300,
              edgecolors='white', linewidth=2, zorder=5)
    
    # Título com informação
    if idx == 0:
        title = f'Iteracao {idx + 1}: INICIALIZACAO'
    else:
        # Calcular movimento
        prev_centroids = kmeans.history[idx - 1]['centroids']
        movement = np.sqrt(np.sum((centroids - prev_centroids) ** 2))
        title = f'Iteracao {idx + 1}: Movimento={movement:.3f}'
    
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('Feature 1', fontsize=9)
    ax.set_ylabel('Feature 2', fontsize=9)

plt.suptitle('Visualizacao Passo a Passo do K-Means (k=3)', 
            fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
plt.show()

# ============================================================================
# Visualização detalhada de uma única iteração
# ============================================================================

print("\nCriando visualizacao detalhada de uma iteracao...")

fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# Escolher uma iteração intermediária
iteration_idx = min(2, len(kmeans.history) - 1)
iteration_data = kmeans.history[iteration_idx]
centroids = iteration_data['centroids']
labels = iteration_data['labels']

# Plot 1: Pontos e centroides
ax = axes[0, 0]
for i in range(3):
    cluster_points = X[labels == i]
    ax.scatter(cluster_points[:, 0], cluster_points[:, 1],
              c=[colors[i]], s=100, alpha=0.6,
              edgecolors='black', linewidth=1, label=f'Cluster {i}')

ax.scatter(centroids[:, 0], centroids[:, 1],
          c='black', marker='X', s=400,
          edgecolors='white', linewidth=2, zorder=5, label='Centroides')
ax.set_title(f'Iteracao {iteration_idx + 1}: Clusters e Centroides', 
            fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlabel('Feature 1', fontsize=11)
ax.set_ylabel('Feature 2', fontsize=11)

# Plot 2: Distâncias ao centroide mais próximo
ax = axes[0, 1]
for i in range(3):
    cluster_points = X[labels == i]
    ax.scatter(cluster_points[:, 0], cluster_points[:, 1],
              c=[colors[i]], s=100, alpha=0.6,
              edgecolors='black', linewidth=1)
    
    # Desenhar linhas de cada ponto ao seu centroide
    for point in cluster_points[::3]:  # Desenhar apenas alguns para não poluir
        ax.plot([point[0], centroids[i, 0]], 
               [point[1], centroids[i, 1]],
               'k-', alpha=0.2, linewidth=0.5)

ax.scatter(centroids[:, 0], centroids[:, 1],
          c='black', marker='X', s=400,
          edgecolors='white', linewidth=2, zorder=5)
ax.set_title('Distancias de Cada Ponto ao Seu Centroide', 
            fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.set_xlabel('Feature 1', fontsize=11)
ax.set_ylabel('Feature 2', fontsize=11)

# Plot 3: Evolução da inércia
ax = axes[1, 0]
inertias = []
for i, hist in enumerate(kmeans.history):
    kmeans_temp = KMeans(k=3)
    kmeans_temp.centroids = hist['centroids']
    kmeans_temp.labels = hist['labels']
    kmeans_temp.k = 3
    inertias.append(kmeans_temp.calculate_inertia(X))

ax.plot(range(1, len(inertias) + 1), inertias, 'bo-', linewidth=2, markersize=10)
ax.axvline(x=iteration_idx + 1, color='red', linestyle='--', linewidth=2, 
          label=f'Iteracao Atual ({iteration_idx + 1})')
ax.set_xlabel('Iteracao', fontsize=11)
ax.set_ylabel('Inercia (WCSS)', fontsize=11)
ax.set_title('Evolucao da Inercia ao Longo das Iteracoes', 
            fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.legend()

# Anotar valores
for i, inertia in enumerate(inertias[::2]):  # Anotar valores alternados
    ax.annotate(f'{inertia:.0f}', 
               xy=(i*2 + 1, inertia), 
               xytext=(0, 10), 
               textcoords='offset points',
               fontsize=9, ha='center')

# Plot 4: Estatísticas dos clusters
ax = axes[1, 1]
ax.axis('off')

# Calcular estatísticas
stats_text = "ESTATISTICAS DOS CLUSTERS\n"
stats_text += "=" * 40 + "\n\n"

for i in range(3):
    cluster_points = X[labels == i]
    cluster_size = len(cluster_points)
    cluster_mean = cluster_points.mean(axis=0)
    cluster_std = cluster_points.std(axis=0)
    
    stats_text += f"Cluster {i}:\n"
    stats_text += f"  Tamanho: {cluster_size} pontos ({cluster_size/len(X)*100:.1f}%)\n"
    stats_text += f"  Centro: [{cluster_mean[0]:.2f}, {cluster_mean[1]:.2f}]\n"
    stats_text += f"  Desvio: [{cluster_std[0]:.2f}, {cluster_std[1]:.2f}]\n"
    
    # Calcular inércia do cluster
    cluster_inertia = np.sum((cluster_points - centroids[i]) ** 2)
    stats_text += f"  Inercia: {cluster_inertia:.2f}\n\n"

total_inertia = kmeans_temp.calculate_inertia(X)
stats_text += f"Inercia Total: {total_inertia:.2f}\n"
stats_text += f"Iteracoes ate convergencia: {len(kmeans.history)}\n"

ax.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
       verticalalignment='center',
       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

plt.suptitle(f'Analise Detalhada - Iteracao {iteration_idx + 1}', 
            fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
plt.show()

# ============================================================================
# Comparação antes vs depois
# ============================================================================

print("\nCriando comparacao antes vs depois...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Antes (dados sem clusters)
ax1.scatter(X[:, 0], X[:, 1], c='gray', s=100, alpha=0.5,
           edgecolors='black', linewidth=1)
ax1.set_title('ANTES: Dados Nao Organizados', fontsize=14, fontweight='bold')
ax1.set_xlabel('Feature 1', fontsize=12)
ax1.set_ylabel('Feature 2', fontsize=12)
ax1.grid(True, alpha=0.3)
ax1.text(0.5, 0.95, 'Nao sabemos quais pontos sao similares',
        transform=ax1.transAxes, ha='center', va='top',
        fontsize=11, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

# Depois (com clusters)
for i in range(3):
    cluster_points = X[kmeans.labels == i]
    ax2.scatter(cluster_points[:, 0], cluster_points[:, 1],
               c=[colors[i]], s=100, alpha=0.6,
               edgecolors='black', linewidth=1, label=f'Cluster {i}')

ax2.scatter(kmeans.centroids[:, 0], kmeans.centroids[:, 1],
           c='black', marker='X', s=400,
           edgecolors='white', linewidth=2, zorder=5, label='Centroides')
ax2.set_title(f'DEPOIS: {kmeans.k} Clusters Identificados', fontsize=14, fontweight='bold')
ax2.set_xlabel('Feature 1', fontsize=12)
ax2.set_ylabel('Feature 2', fontsize=12)
ax2.legend(loc='best', fontsize=11)
ax2.grid(True, alpha=0.3)
ax2.text(0.5, 0.95, f'Pontos organizados em {kmeans.k} grupos distintos!',
        transform=ax2.transAxes, ha='center', va='top',
        fontsize=11, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

plt.suptitle('O Que o K-Means Faz: Encontrar Grupos nos Dados', 
            fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
plt.show()

print("\n" + "=" * 70)
print("VISUALIZACAO CONCLUIDA!")
print("=" * 70)
print("\nO K-Means e um algoritmo iterativo que:")
print("1. Comeca com centroides aleatorios")
print("2. Atribui cada ponto ao centroide mais proximo")
print("3. Recalcula os centroides")
print("4. Repete ate convergir")
print("\nResultado: Dados organizados em grupos similares!")

