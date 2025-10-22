# Teoria do Algoritmo K-Means

## 📚 Introdução

O **K-Means** é um dos algoritmos de clustering (agrupamento) mais populares e amplamente utilizados em Machine Learning. Foi proposto por Stuart Lloyd em 1957 e é um método de aprendizado não supervisionado.

## 🎯 Objetivo

O objetivo do K-Means é particionar um conjunto de N observações em K clusters, onde cada observação pertence ao cluster com a média (centroide) mais próxima.

## 🧮 Definição Matemática

Dado um conjunto de observações **X** = {x₁, x₂, ..., xₙ}, onde cada xᵢ ∈ ℝᵈ, o K-Means busca particionar as N observações em K conjuntos **S** = {S₁, S₂, ..., Sₖ} minimizando a variância intra-cluster (WCSS - Within-Cluster Sum of Squares):

```
argmin Σ(i=1 até k) Σ(x∈Sᵢ) ||x - μᵢ||²
```

Onde:
- **μᵢ** é a média (centroide) dos pontos em Sᵢ
- **||x - μᵢ||²** é a distância euclidiana quadrada

## 🔄 Algoritmo Passo a Passo

### 1. **Inicialização**
Escolher K pontos aleatoriamente do dataset como centroides iniciais.

**Métodos de inicialização:**
- **Aleatório**: Seleciona K pontos aleatórios
- **K-Means++**: Método mais sofisticado que escolhe centroides distantes entre si
- **Manual**: Especificar centroides iniciais

### 2. **Atribuição (Assignment Step)**
Atribuir cada ponto ao centroide mais próximo, formando K clusters.

```
Cᵢ = {xₚ : ||xₚ - μᵢ|| ≤ ||xₚ - μⱼ|| para todo j ≠ i}
```

Para cada ponto xₚ:
1. Calcular a distância para todos os K centroides
2. Atribuir ao cluster do centroide mais próximo

### 3. **Atualização (Update Step)**
Recalcular os centroides como a média de todos os pontos atribuídos a cada cluster.

```
μᵢ = (1/|Sᵢ|) Σ(x∈Sᵢ) x
```

### 4. **Convergência**
Repetir os passos 2 e 3 até:
- Os centroides não se moverem mais (ou moverem menos que um limiar ε)
- Atingir o número máximo de iterações
- As atribuições de cluster não mudarem

## 📊 Distância Euclidiana

A distância euclidiana entre dois pontos x = (x₁, x₂, ..., xₐ) e y = (y₁, y₂, ..., yₐ) é:

```
d(x, y) = √(Σ(i=1 até d) (xᵢ - yᵢ)²)
```

Para 2D (x₁, x₂) e (y₁, y₂):
```
d = √((x₁ - y₁)² + (x₂ - y₂)²)
```

## 🎲 Complexidade

- **Tempo**: O(n × k × i × d)
  - n = número de pontos
  - k = número de clusters
  - i = número de iterações
  - d = dimensionalidade

- **Espaço**: O(n × d)

## 🔍 Método do Cotovelo (Elbow Method)

Usado para encontrar o número ideal de clusters K.

### Como funciona:
1. Execute K-Means para diferentes valores de K (ex: 2 a 10)
2. Para cada K, calcule a **inércia** (WCSS)
3. Plote K vs Inércia
4. Procure o "cotovelo" no gráfico

### Inércia (WCSS):
```
WCSS = Σ(i=1 até k) Σ(x∈Cᵢ) ||x - μᵢ||²
```

O "cotovelo" indica onde adicionar mais clusters tem retorno decrescente.

## ✅ Vantagens

1. **Simples e Intuitivo**: Fácil de entender e implementar
2. **Eficiente**: Rápido para grandes datasets
3. **Escalável**: Funciona bem com muitos dados
4. **Garantia de Convergência**: Sempre converge (pode ser mínimo local)
5. **Versátil**: Aplicável a diversos problemas

## ❌ Limitações

1. **Necessita especificar K**: Número de clusters deve ser definido a priori
2. **Sensível à inicialização**: Diferentes inicializações podem dar resultados diferentes
3. **Assume clusters esféricos**: Não funciona bem com clusters de formas irregulares
4. **Sensível a outliers**: Pontos extremos afetam os centroides
5. **Assume clusters de tamanho similar**: Pode ter dificuldades com clusters desbalanceados
6. **Mínimos locais**: Pode convergir para soluções subótimas

## 🎯 Aplicações Práticas

### 1. **Segmentação de Clientes**
Agrupar clientes com comportamentos similares para marketing direcionado.

### 2. **Compressão de Imagens**
Reduzir o número de cores em uma imagem agrupando cores similares.

### 3. **Análise de Documentos**
Agrupar documentos similares por tópico.

### 4. **Detecção de Anomalias**
Identificar pontos que não pertencem a nenhum cluster principal.

### 5. **Pré-processamento**
Reduzir dados antes de aplicar outros algoritmos.

### 6. **Análise de Redes Sociais**
Identificar comunidades em grafos sociais.

### 7. **Bioinformática**
Agrupar genes ou proteínas com expressões similares.

## 🔧 Variantes do K-Means

### 1. **K-Means++**
Melhora a inicialização dos centroides para convergência mais rápida.

### 2. **Mini-Batch K-Means**
Usa subconjuntos aleatórios para acelerar o processamento em grandes datasets.

### 3. **Fuzzy C-Means**
Permite que pontos pertençam a múltiplos clusters com diferentes graus de pertencimento.

### 4. **K-Medoids (PAM)**
Usa pontos reais do dataset como centroides, mais robusto a outliers.

### 5. **K-Modes**
Versão para dados categóricos.

## 📈 Métricas de Avaliação

### 1. **Inércia (WCSS)**
Soma das distâncias quadradas de cada ponto ao seu centroide.
- Menor é melhor
- Não normalizada (depende da escala)

### 2. **Silhouette Score**
Mede quão similar um ponto é ao seu próprio cluster comparado a outros clusters.
- Varia de -1 a 1
- Valores próximos de 1 indicam boa clusterização

```
s(i) = (b(i) - a(i)) / max(a(i), b(i))
```
Onde:
- a(i) = distância média intra-cluster
- b(i) = distância média ao cluster mais próximo

### 3. **Calinski-Harabasz Index**
Razão entre dispersão entre clusters e dentro dos clusters.
- Maior é melhor

### 4. **Davies-Bouldin Index**
Média da similaridade entre cada cluster e seu mais similar.
- Menor é melhor

## 💡 Dicas Práticas

### Pré-processamento:
1. **Normalizar/Padronizar** os dados (importante!)
2. **Remover outliers** extremos
3. **Reduzir dimensionalidade** se necessário (PCA)

### Durante o treinamento:
1. **Executar múltiplas vezes** com diferentes inicializações
2. **Usar K-Means++** para inicialização
3. **Validar com múltiplas métricas**

### Escolhendo K:
1. Usar o **método do cotovelo**
2. Calcular **Silhouette Score** para diferentes K
3. Considerar o **conhecimento do domínio**
4. Testar **diferentes valores** e avaliar resultados

## 🔬 Exemplo Numérico

### Dataset:
```
A = (2, 2)
B = (2, 3)
C = (8, 8)
D = (8, 9)
```

### K = 2

**Inicialização**: μ₁ = (2, 2), μ₂ = (8, 8)

**Iteração 1:**
- Atribuição:
  - A, B → Cluster 1
  - C, D → Cluster 2
- Atualização:
  - μ₁ = ((2+2)/2, (2+3)/2) = (2, 2.5)
  - μ₂ = ((8+8)/2, (8+9)/2) = (8, 8.5)

**Iteração 2:**
- Atribuição: não muda
- Atualização: não muda
- **Convergência!**

## 📚 Referências

1. Lloyd, S. P. (1982). "Least squares quantization in PCM"
2. MacQueen, J. B. (1967). "Some Methods for classification and Analysis of Multivariate Observations"
3. Arthur, D. & Vassilvitskii, S. (2007). "k-means++: The Advantages of Careful Seeding"

## 🎓 Conclusão

O K-Means é uma ferramenta poderosa e versátil para análise exploratória de dados. Apesar de suas limitações, continua sendo um dos algoritmos mais utilizados devido à sua simplicidade, eficiência e eficácia em muitos problemas práticos.

### Quando usar K-Means:
- ✅ Dados numéricos
- ✅ Clusters aproximadamente esféricos
- ✅ Clusters de tamanho similar
- ✅ Dataset grande (eficiente)
- ✅ Número de clusters conhecido ou estimável

### Quando evitar K-Means:
- ❌ Clusters de formas irregulares
- ❌ Clusters muito desbalanceados
- ❌ Muitos outliers
- ❌ Dados categóricos (usar K-Modes)
- ❌ Necessita clustering hierárquico

