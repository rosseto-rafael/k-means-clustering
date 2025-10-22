"""
Exemplo: Usando K-Means com Seus Próprios Dados
================================================

Este exemplo mostra como aplicar K-Means a seus próprios dados,
incluindo normalização e análise dos resultados.
"""

from kmeans import KMeans, find_optimal_k, plot_elbow_curve
import numpy as np
import matplotlib.pyplot as plt

print("=" * 70)
print("EXEMPLO: K-MEANS COM DADOS PROPRIOS")
print("=" * 70)

# =============================================================================
# CENARIO 1: Dados de um arquivo CSV
# =============================================================================
print("\n" + "=" * 70)
print("CENARIO 1: Carregar dados de arquivo CSV")
print("=" * 70)
print("""
Para carregar seus dados de um arquivo CSV:

# Exemplo 1: CSV simples (sem cabeçalho)
X = np.loadtxt('dados.csv', delimiter=',')

# Exemplo 2: CSV com cabeçalho
X = np.loadtxt('dados.csv', delimiter=',', skiprows=1)

# Exemplo 3: Selecionar apenas algumas colunas
data = np.loadtxt('dados.csv', delimiter=',', skiprows=1)
X = data[:, [0, 1]]  # Seleciona colunas 0 e 1

# Exemplo 4: Usando pandas (se disponivel)
import pandas as pd
df = pd.read_csv('dados.csv')
X = df[['coluna1', 'coluna2']].values
""")

# =============================================================================
# CENARIO 2: Criar dados manualmente
# =============================================================================
print("\n" + "=" * 70)
print("CENARIO 2: Dados criados manualmente")
print("=" * 70)

# Exemplo: Dados de clientes (Idade, Gasto Anual em $1000)
dados_clientes = np.array([
    # [Idade, Gasto]
    [25, 15], [28, 18], [30, 20], [35, 22], [32, 25],  # Grupo 1: Jovens, gasto moderado
    [45, 45], [50, 50], [48, 48], [52, 55], [47, 52],  # Grupo 2: Meia idade, alto gasto
    [60, 30], [65, 28], [62, 32], [68, 25], [70, 27],  # Grupo 3: Idosos, gasto moderado
    [22, 8],  [24, 10], [26, 12], [23, 9],  [21, 11],  # Grupo 4: Jovens, baixo gasto
])

print(f"\nDataset criado: {dados_clientes.shape[0]} clientes")
print(f"Features: Idade e Gasto Anual (em $1000)")
print(f"\nPrimeiras 5 linhas:")
print(dados_clientes[:5])

# =============================================================================
# PASSO 1: Visualizar os dados originais
# =============================================================================
print("\n" + "=" * 70)
print("PASSO 1: Visualizar dados originais")
print("=" * 70)

plt.figure(figsize=(10, 8))
plt.scatter(dados_clientes[:, 0], dados_clientes[:, 1], 
           c='gray', s=100, alpha=0.6, edgecolors='black', linewidth=1)
plt.xlabel('Idade', fontsize=12)
plt.ylabel('Gasto Anual ($1000)', fontsize=12)
plt.title('Dados de Clientes - Original', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

# Adicionar anotações para alguns pontos
for i in range(0, len(dados_clientes), 5):
    plt.annotate(f'{i}', 
                xy=(dados_clientes[i, 0], dados_clientes[i, 1]),
                xytext=(5, 5), textcoords='offset points',
                fontsize=8, alpha=0.7)

plt.tight_layout()
plt.show()

# =============================================================================
# PASSO 2: Normalização dos dados (IMPORTANTE!)
# =============================================================================
print("\n" + "=" * 70)
print("PASSO 2: Normalizar os dados")
print("=" * 70)
print("""
IMPORTANTE: Normalizar os dados é crucial quando as features
têm escalas diferentes (ex: idade vs salário).

Métodos de normalização:
1. Min-Max Scaling: escala para [0, 1]
2. Z-Score (Standardization): média 0, desvio padrão 1
""")

# Calcular estatísticas originais
print(f"\nEstatisticas originais:")
print(f"  Idade: min={dados_clientes[:, 0].min():.1f}, "
      f"max={dados_clientes[:, 0].max():.1f}, "
      f"media={dados_clientes[:, 0].mean():.1f}")
print(f"  Gasto: min={dados_clientes[:, 1].min():.1f}, "
      f"max={dados_clientes[:, 1].max():.1f}, "
      f"media={dados_clientes[:, 1].mean():.1f}")

# Método 1: Z-Score Normalization
def normalize_zscore(X):
    """Normalização Z-Score (média 0, desvio padrão 1)"""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    return (X - mean) / std, mean, std

def denormalize_zscore(X_norm, mean, std):
    """Reverte a normalização Z-Score"""
    return X_norm * std + mean

X_normalized, mean, std = normalize_zscore(dados_clientes)

print(f"\nApos normalizacao Z-Score:")
print(f"  Feature 0: media={X_normalized[:, 0].mean():.6f}, std={X_normalized[:, 0].std():.6f}")
print(f"  Feature 1: media={X_normalized[:, 1].mean():.6f}, std={X_normalized[:, 1].std():.6f}")

# =============================================================================
# PASSO 3: Encontrar o K ideal
# =============================================================================
print("\n" + "=" * 70)
print("PASSO 3: Encontrar o K ideal")
print("=" * 70)

k_values, inertias = find_optimal_k(X_normalized, range(2, 8), n_runs=5)
plot_elbow_curve(k_values, inertias)

print("\nAnalise da curva do cotovelo para escolher K...")
print("Procure o ponto onde a curva 'quebra' (cotovelo)")

# =============================================================================
# PASSO 4: Treinar o modelo com K escolhido
# =============================================================================
print("\n" + "=" * 70)
print("PASSO 4: Treinar K-Means com K=4")
print("=" * 70)

K_ESCOLHIDO = 4
kmeans = KMeans(k=K_ESCOLHIDO, max_iterations=100, tolerance=1e-4)
kmeans.fit(X_normalized, verbose=True)

# =============================================================================
# PASSO 5: Analisar os resultados
# =============================================================================
print("\n" + "=" * 70)
print("PASSO 5: Analisar os resultados")
print("=" * 70)

# Desnormalizar centroides para interpretação
centroides_originais = denormalize_zscore(kmeans.centroids, mean, std)

print("\nCaracteristicas de cada cluster:")
print("-" * 70)

for i in range(K_ESCOLHIDO):
    cluster_indices = np.where(kmeans.labels == i)[0]
    cluster_data = dados_clientes[cluster_indices]
    
    print(f"\nCluster {i}: {len(cluster_indices)} clientes ({len(cluster_indices)/len(dados_clientes)*100:.1f}%)")
    print(f"  Centroide: Idade={centroides_originais[i, 0]:.1f}, Gasto=${centroides_originais[i, 1]:.1f}k")
    print(f"  Idade: min={cluster_data[:, 0].min():.1f}, "
          f"max={cluster_data[:, 0].max():.1f}, "
          f"media={cluster_data[:, 0].mean():.1f}")
    print(f"  Gasto: min={cluster_data[:, 1].min():.1f}, "
          f"max={cluster_data[:, 1].max():.1f}, "
          f"media={cluster_data[:, 1].mean():.1f}")

# =============================================================================
# PASSO 6: Visualizar clusters
# =============================================================================
print("\n" + "=" * 70)
print("PASSO 6: Visualizar clusters identificados")
print("=" * 70)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

# Plot 1: Dados normalizados
colors = plt.cm.rainbow(np.linspace(0, 1, K_ESCOLHIDO))

for i in range(K_ESCOLHIDO):
    cluster_points = X_normalized[kmeans.labels == i]
    ax1.scatter(cluster_points[:, 0], cluster_points[:, 1],
               c=[colors[i]], label=f'Cluster {i}',
               s=100, alpha=0.6, edgecolors='black', linewidth=1)

ax1.scatter(kmeans.centroids[:, 0], kmeans.centroids[:, 1],
           c='black', marker='X', s=400,
           label='Centroides', edgecolors='white', linewidth=2)
ax1.set_xlabel('Idade (normalizada)', fontsize=12)
ax1.set_ylabel('Gasto (normalizado)', fontsize=12)
ax1.set_title('Clusters - Dados Normalizados', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Dados originais
for i in range(K_ESCOLHIDO):
    cluster_points = dados_clientes[kmeans.labels == i]
    ax2.scatter(cluster_points[:, 0], cluster_points[:, 1],
               c=[colors[i]], label=f'Cluster {i}',
               s=100, alpha=0.6, edgecolors='black', linewidth=1)

ax2.scatter(centroides_originais[:, 0], centroides_originais[:, 1],
           c='black', marker='X', s=400,
           label='Centroides', edgecolors='white', linewidth=2)
ax2.set_xlabel('Idade', fontsize=12)
ax2.set_ylabel('Gasto Anual ($1000)', fontsize=12)
ax2.set_title('Clusters - Escala Original', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# =============================================================================
# PASSO 7: Fazer predições para novos clientes
# =============================================================================
print("\n" + "=" * 70)
print("PASSO 7: Classificar novos clientes")
print("=" * 70)

# Novos clientes
novos_clientes = np.array([
    [28, 12],  # Cliente jovem, baixo gasto
    [45, 60],  # Cliente meia-idade, alto gasto
    [65, 25],  # Cliente idoso, gasto moderado
])

print("\nNovos clientes para classificar:")
for i, cliente in enumerate(novos_clientes):
    print(f"  Cliente {i+1}: Idade={cliente[0]}, Gasto=${cliente[1]}k")

# Normalizar novos clientes com os mesmos parâmetros
novos_clientes_norm = (novos_clientes - mean) / std

# Predizer clusters
predicoes = kmeans.predict(novos_clientes_norm)

print("\nClassificacao:")
for i, (cliente, cluster) in enumerate(zip(novos_clientes, predicoes)):
    print(f"  Cliente {i+1} [Idade={cliente[0]}, Gasto=${cliente[1]}k] -> Cluster {cluster}")

# =============================================================================
# PASSO 8: Salvar resultados
# =============================================================================
print("\n" + "=" * 70)
print("PASSO 8: Salvar resultados")
print("=" * 70)

# Adicionar labels aos dados originais
dados_com_clusters = np.column_stack([dados_clientes, kmeans.labels])

print("\nVoce pode salvar os resultados:")
print("""
# Salvar clusters
np.savetxt('clientes_clusterizados.csv', dados_com_clusters, 
          delimiter=',', header='Idade,Gasto,Cluster', comments='')

# Salvar centroides
np.savetxt('centroides.csv', centroides_originais,
          delimiter=',', header='Idade,Gasto', comments='')
""")

print("\nPrimeiras linhas com clusters atribuidos:")
print("Idade | Gasto | Cluster")
print("-" * 30)
for i in range(min(10, len(dados_com_clusters))):
    print(f"{dados_com_clusters[i, 0]:>5.0f} | {dados_com_clusters[i, 1]:>5.0f} | {dados_com_clusters[i, 2]:>7.0f}")

print("\n" + "=" * 70)
print("EXEMPLO CONCLUIDO!")
print("=" * 70)
print("""
PROXIMOS PASSOS:
1. Experimente com seus proprios dados
2. Ajuste o valor de K conforme necessario
3. Teste diferentes metodos de normalizacao
4. Use as metricas de avaliacao para validar resultados
5. Interprete os clusters no contexto do seu problema
""")

