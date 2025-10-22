"""
Implementação Didática do Algoritmo K-Means
===========================================

O K-Means é um algoritmo de clustering (agrupamento) não supervisionado que
particiona os dados em K grupos baseado na distância euclidiana.

Passos do algoritmo:
1. Inicializar K centroides aleatoriamente
2. Atribuir cada ponto ao centroide mais próximo
3. Recalcular os centroides como a média dos pontos do cluster
4. Repetir os passos 2-3 até convergência
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import Tuple, List
import time


class KMeans:
    """
    Implementação do algoritmo K-Means com visualização.
    
    Parâmetros:
    -----------
    k : int
        Número de clusters desejados
    max_iterations : int
        Número máximo de iterações do algoritmo
    tolerance : float
        Critério de parada baseado no movimento dos centroides
    """
    
    def __init__(self, k: int = 3, max_iterations: int = 100, tolerance: float = 1e-4):
        self.k = k
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.centroids = None
        self.labels = None
        self.history = []  # Armazena o histórico para visualização
        
    def _initialize_centroids(self, X: np.ndarray) -> np.ndarray:
        """
        Inicializa os centroides escolhendo K pontos aleatórios do dataset.
        
        Parâmetros:
        -----------
        X : np.ndarray
            Dataset de forma (n_samples, n_features)
            
        Retorna:
        --------
        centroids : np.ndarray
            K centroides iniciais de forma (k, n_features)
        """
        # Escolhe K índices aleatórios sem repetição
        indices = np.random.choice(X.shape[0], self.k, replace=False)
        return X[indices].copy()
    
    def _calculate_distances(self, X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """
        Calcula a distância euclidiana de cada ponto a cada centroide.
        
        Parâmetros:
        -----------
        X : np.ndarray
            Dataset de forma (n_samples, n_features)
        centroids : np.ndarray
            Centroides atuais de forma (k, n_features)
            
        Retorna:
        --------
        distances : np.ndarray
            Matriz de distâncias de forma (n_samples, k)
        """
        distances = np.zeros((X.shape[0], self.k))
        
        for i, centroid in enumerate(centroids):
            # Distância euclidiana: sqrt(sum((x - centroid)^2))
            distances[:, i] = np.sqrt(np.sum((X - centroid) ** 2, axis=1))
        
        return distances
    
    def _assign_clusters(self, X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """
        Atribui cada ponto ao cluster do centroide mais próximo.
        
        Parâmetros:
        -----------
        X : np.ndarray
            Dataset de forma (n_samples, n_features)
        centroids : np.ndarray
            Centroides atuais de forma (k, n_features)
            
        Retorna:
        --------
        labels : np.ndarray
            Array de rótulos de forma (n_samples,)
        """
        distances = self._calculate_distances(X, centroids)
        # Retorna o índice do centroide mais próximo para cada ponto
        return np.argmin(distances, axis=1)
    
    def _update_centroids(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        Recalcula os centroides como a média dos pontos de cada cluster.
        
        Parâmetros:
        -----------
        X : np.ndarray
            Dataset de forma (n_samples, n_features)
        labels : np.ndarray
            Rótulos atuais de forma (n_samples,)
            
        Retorna:
        --------
        centroids : np.ndarray
            Novos centroides de forma (k, n_features)
        """
        centroids = np.zeros((self.k, X.shape[1]))
        
        for i in range(self.k):
            # Pontos pertencentes ao cluster i
            cluster_points = X[labels == i]
            
            if len(cluster_points) > 0:
                # Média dos pontos do cluster
                centroids[i] = np.mean(cluster_points, axis=0)
            else:
                # Se o cluster está vazio, mantém o centroide anterior ou reinicializa
                centroids[i] = X[np.random.choice(X.shape[0])]
        
        return centroids
    
    def fit(self, X: np.ndarray, verbose: bool = True) -> 'KMeans':
        """
        Treina o modelo K-Means nos dados fornecidos.
        
        Parâmetros:
        -----------
        X : np.ndarray
            Dataset de forma (n_samples, n_features)
        verbose : bool
            Se True, imprime informações sobre o progresso
            
        Retorna:
        --------
        self : KMeans
            Instância treinada
        """
        # Inicialização
        self.centroids = self._initialize_centroids(X)
        self.history = []
        
        if verbose:
            print(f"Iniciando K-Means com k={self.k}")
            print(f"Dataset: {X.shape[0]} amostras, {X.shape[1]} features")
            print("-" * 50)
        
        for iteration in range(self.max_iterations):
            # Passo 1: Atribuir pontos aos clusters
            old_centroids = self.centroids.copy()
            self.labels = self._assign_clusters(X, self.centroids)
            
            # Passo 2: Atualizar centroides
            self.centroids = self._update_centroids(X, self.labels)
            
            # Salvar histórico para visualização
            self.history.append({
                'centroids': self.centroids.copy(),
                'labels': self.labels.copy()
            })
            
            # Verificar convergência
            centroid_shift = np.sqrt(np.sum((self.centroids - old_centroids) ** 2))
            
            if verbose:
                print(f"Iteração {iteration + 1}: Deslocamento dos centroides = {centroid_shift:.6f}")
            
            if centroid_shift < self.tolerance:
                if verbose:
                    print(f"\nConvergência atingida após {iteration + 1} iterações!")
                break
        
        if verbose:
            print("-" * 50)
            print(f"Treinamento concluído com {len(self.history)} iterações")
            self._print_cluster_info(X)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Prediz o cluster para novos pontos.
        
        Parâmetros:
        -----------
        X : np.ndarray
            Novos dados de forma (n_samples, n_features)
            
        Retorna:
        --------
        labels : np.ndarray
            Rótulos preditos de forma (n_samples,)
        """
        if self.centroids is None:
            raise ValueError("O modelo precisa ser treinado antes de fazer predições!")
        
        return self._assign_clusters(X, self.centroids)
    
    def _print_cluster_info(self, X: np.ndarray):
        """Imprime informações sobre os clusters formados."""
        print("\nInformações dos Clusters:")
        for i in range(self.k):
            cluster_size = np.sum(self.labels == i)
            print(f"  Cluster {i}: {cluster_size} pontos ({cluster_size/len(X)*100:.1f}%)")
    
    def plot_clusters(self, X: np.ndarray, iteration: int = -1, figsize: Tuple[int, int] = (10, 8)):
        """
        Visualiza os clusters em 2D.
        
        Parâmetros:
        -----------
        X : np.ndarray
            Dataset de forma (n_samples, 2)
        iteration : int
            Qual iteração mostrar (-1 para a última)
        figsize : tuple
            Tamanho da figura
        """
        if X.shape[1] != 2:
            print("Visualização disponível apenas para dados 2D!")
            return
        
        if iteration == -1:
            centroids = self.centroids
            labels = self.labels
            title = f"K-Means Final (k={self.k})"
        else:
            if iteration >= len(self.history):
                print(f"Iteração {iteration} não existe no histórico!")
                return
            centroids = self.history[iteration]['centroids']
            labels = self.history[iteration]['labels']
            title = f"K-Means - Iteração {iteration + 1}"
        
        plt.figure(figsize=figsize)
        
        # Cores para os clusters
        colors = plt.cm.rainbow(np.linspace(0, 1, self.k))
        
        # Plotar pontos de cada cluster
        for i in range(self.k):
            cluster_points = X[labels == i]
            plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                       c=[colors[i]], label=f'Cluster {i}', 
                       alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        
        # Plotar centroides
        plt.scatter(centroids[:, 0], centroids[:, 1], 
                   c='black', marker='X', s=300, 
                   label='Centroides', edgecolors='white', linewidth=2)
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Feature 1', fontsize=12)
        plt.ylabel('Feature 2', fontsize=12)
        plt.legend(loc='best', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_evolution(self, X: np.ndarray, figsize: Tuple[int, int] = (15, 10)):
        """
        Visualiza a evolução do algoritmo através das iterações.
        
        Parâmetros:
        -----------
        X : np.ndarray
            Dataset de forma (n_samples, 2)
        figsize : tuple
            Tamanho da figura
        """
        if X.shape[1] != 2:
            print("Visualização disponível apenas para dados 2D!")
            return
        
        # Mostrar no máximo 9 iterações
        num_plots = min(9, len(self.history))
        rows = int(np.ceil(num_plots / 3))
        
        fig, axes = plt.subplots(rows, 3, figsize=figsize)
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        colors = plt.cm.rainbow(np.linspace(0, 1, self.k))
        
        for idx in range(num_plots):
            row = idx // 3
            col = idx % 3
            ax = axes[row, col]
            
            # Selecionar iterações espaçadas uniformemente
            iteration = int(idx * (len(self.history) - 1) / (num_plots - 1)) if num_plots > 1 else 0
            centroids = self.history[iteration]['centroids']
            labels = self.history[iteration]['labels']
            
            # Plotar clusters
            for i in range(self.k):
                cluster_points = X[labels == i]
                ax.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                          c=[colors[i]], alpha=0.6, s=30, 
                          edgecolors='black', linewidth=0.3)
            
            # Plotar centroides
            ax.scatter(centroids[:, 0], centroids[:, 1], 
                      c='black', marker='X', s=200, 
                      edgecolors='white', linewidth=1.5)
            
            ax.set_title(f'Iteração {iteration + 1}', fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        # Remover eixos vazios
        for idx in range(num_plots, rows * 3):
            row = idx // 3
            col = idx % 3
            fig.delaxes(axes[row, col])
        
        plt.suptitle(f'Evolução do K-Means (k={self.k})', 
                     fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.show()
    
    def calculate_inertia(self, X: np.ndarray) -> float:
        """
        Calcula a inércia (soma das distâncias quadradas aos centroides).
        
        Parâmetros:
        -----------
        X : np.ndarray
            Dataset de forma (n_samples, n_features)
            
        Retorna:
        --------
        inertia : float
            Valor da inércia
        """
        inertia = 0
        for i in range(self.k):
            cluster_points = X[self.labels == i]
            if len(cluster_points) > 0:
                inertia += np.sum((cluster_points - self.centroids[i]) ** 2)
        return inertia


def find_optimal_k(X: np.ndarray, k_range: range, n_runs: int = 5) -> Tuple[List[float], List[float]]:
    """
    Usa o método do cotovelo (elbow method) para encontrar o K ideal.
    
    Parâmetros:
    -----------
    X : np.ndarray
        Dataset de forma (n_samples, n_features)
    k_range : range
        Range de valores de K para testar
    n_runs : int
        Número de execuções para cada K (para reduzir variância)
        
    Retorna:
    --------
    k_values : list
        Valores de K testados
    inertias : list
        Inércia média para cada K
    """
    k_values = list(k_range)
    inertias = []
    
    print("Buscando o K ideal usando o Método do Cotovelo...")
    print("-" * 50)
    
    for k in k_values:
        inertia_runs = []
        for _ in range(n_runs):
            kmeans = KMeans(k=k, max_iterations=100, tolerance=1e-4)
            kmeans.fit(X, verbose=False)
            inertia_runs.append(kmeans.calculate_inertia(X))
        
        avg_inertia = np.mean(inertia_runs)
        inertias.append(avg_inertia)
        print(f"K={k}: Inércia média = {avg_inertia:.2f}")
    
    print("-" * 50)
    
    return k_values, inertias


def plot_elbow_curve(k_values: List[int], inertias: List[float], figsize: Tuple[int, int] = (10, 6)):
    """
    Plota a curva do cotovelo para visualizar o K ideal.
    
    Parâmetros:
    -----------
    k_values : list
        Valores de K testados
    inertias : list
        Inércia para cada K
    figsize : tuple
        Tamanho da figura
    """
    plt.figure(figsize=figsize)
    plt.plot(k_values, inertias, 'bo-', linewidth=2, markersize=10)
    plt.xlabel('Número de Clusters (k)', fontsize=12)
    plt.ylabel('Inércia', fontsize=12)
    plt.title('Método do Cotovelo para Determinar K Ideal', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xticks(k_values)
    
    # Adicionar anotações
    for i, (k, inertia) in enumerate(zip(k_values, inertias)):
        plt.annotate(f'{inertia:.0f}', 
                    xy=(k, inertia), 
                    xytext=(5, 5), 
                    textcoords='offset points',
                    fontsize=9)
    
    plt.tight_layout()
    plt.show()


def generate_sample_data(n_samples: int = 300, n_clusters: int = 3, 
                        random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gera dados sintéticos para demonstração do K-Means.
    
    Parâmetros:
    -----------
    n_samples : int
        Número total de amostras
    n_clusters : int
        Número de clusters verdadeiros nos dados
    random_state : int
        Seed para reprodutibilidade
        
    Retorna:
    --------
    X : np.ndarray
        Dataset gerado de forma (n_samples, 2)
    true_labels : np.ndarray
        Rótulos verdadeiros
    """
    np.random.seed(random_state)
    
    X = []
    true_labels = []
    samples_per_cluster = n_samples // n_clusters
    
    # Gerar clusters com centros aleatórios
    for i in range(n_clusters):
        # Centro aleatório
        center_x = np.random.uniform(-10, 10)
        center_y = np.random.uniform(-10, 10)
        
        # Gerar pontos ao redor do centro com distribuição gaussiana
        cluster_x = np.random.normal(center_x, 2, samples_per_cluster)
        cluster_y = np.random.normal(center_y, 2, samples_per_cluster)
        
        cluster_points = np.column_stack([cluster_x, cluster_y])
        X.append(cluster_points)
        true_labels.extend([i] * samples_per_cluster)
    
    X = np.vstack(X)
    true_labels = np.array(true_labels)
    
    # Embaralhar os dados
    indices = np.random.permutation(len(X))
    X = X[indices]
    true_labels = true_labels[indices]
    
    return X, true_labels


if __name__ == "__main__":
    # Configuração
    np.random.seed(42)
    
    print("=" * 70)
    print("DEMONSTRAÇÃO DO ALGORITMO K-MEANS")
    print("=" * 70)
    print()
    
    # Gerar dados de exemplo
    print("Gerando dados sintéticos...")
    X, true_labels = generate_sample_data(n_samples=300, n_clusters=4, random_state=42)
    print(f"Dataset gerado: {X.shape[0]} amostras, {X.shape[1]} features")
    print()
    
    # Visualizar dados originais
    plt.figure(figsize=(10, 8))
    plt.scatter(X[:, 0], X[:, 1], c=true_labels, cmap='rainbow', 
               alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    plt.title('Dados Original (Clusters Verdadeiros)', fontsize=14, fontweight='bold')
    plt.xlabel('Feature 1', fontsize=12)
    plt.ylabel('Feature 2', fontsize=12)
    plt.colorbar(label='Cluster Verdadeiro')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Encontrar K ideal usando método do cotovelo
    print("\n" + "=" * 70)
    k_values, inertias = find_optimal_k(X, range(2, 8), n_runs=5)
    plot_elbow_curve(k_values, inertias)
    print()
    
    # Treinar K-Means com K=4
    print("=" * 70)
    kmeans = KMeans(k=4, max_iterations=100, tolerance=1e-4)
    kmeans.fit(X, verbose=True)
    print()
    
    # Visualizar resultado final
    print("Visualizando resultado final...")
    kmeans.plot_clusters(X)
    
    # Visualizar evolução
    print("Visualizando evolução do algoritmo...")
    kmeans.plot_evolution(X)
    
    # Calcular e exibir inércia
    inertia = kmeans.calculate_inertia(X)
    print(f"\nInércia final: {inertia:.2f}")
    
    # Exemplo de predição para novos pontos
    print("\n" + "=" * 70)
    print("PREDIÇÃO PARA NOVOS PONTOS")
    print("=" * 70)
    
    new_points = np.array([
        [0, 0],
        [5, 5],
        [-5, -5],
        [10, 10]
    ])
    
    predictions = kmeans.predict(new_points)
    
    print("\nNovos pontos e seus clusters preditos:")
    for i, (point, cluster) in enumerate(zip(new_points, predictions)):
        print(f"  Ponto {i+1}: {point} -> Cluster {cluster}")
    
    # Visualizar predições
    plt.figure(figsize=(10, 8))
    
    # Plotar dados de treinamento
    colors = plt.cm.rainbow(np.linspace(0, 1, kmeans.k))
    for i in range(kmeans.k):
        cluster_points = X[kmeans.labels == i]
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                   c=[colors[i]], label=f'Cluster {i}', 
                   alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    # Plotar centroides
    plt.scatter(kmeans.centroids[:, 0], kmeans.centroids[:, 1], 
               c='black', marker='X', s=300, 
               label='Centroides', edgecolors='white', linewidth=2)
    
    # Plotar novos pontos
    plt.scatter(new_points[:, 0], new_points[:, 1], 
               c='red', marker='*', s=500, 
               label='Novos Pontos', edgecolors='black', linewidth=2)
    
    plt.title('Predição de Clusters para Novos Pontos', fontsize=14, fontweight='bold')
    plt.xlabel('Feature 1', fontsize=12)
    plt.ylabel('Feature 2', fontsize=12)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print("\n" + "=" * 70)
    print("DEMONSTRAÇÃO CONCLUÍDA!")
    print("=" * 70)

