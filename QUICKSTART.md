# 🚀 Guia Rápido de Início

## Instalação em 2 passos

```bash
# 1. Instalar dependências
pip install numpy matplotlib

# 2. Executar exemplo simples
python exemplo_simples.py
```

## Uso Básico (5 linhas de código)

```python
from kmeans import KMeans, generate_sample_data

X, _ = generate_sample_data(n_samples=200, n_clusters=3)  # Gerar dados
kmeans = KMeans(k=3)                                       # Criar modelo
kmeans.fit(X)                                               # Treinar
kmeans.plot_clusters(X)                                     # Visualizar
```

## Escolher K Ideal

```python
from kmeans import find_optimal_k, plot_elbow_curve

k_values, inertias = find_optimal_k(X, range(2, 10))
plot_elbow_curve(k_values, inertias)
# Procure o "cotovelo" na curva!
```

## Seus Próprios Dados

```python
import numpy as np
from kmeans import KMeans

# 1. Carregar dados (exemplo: CSV)
X = np.loadtxt('seus_dados.csv', delimiter=',')

# 2. Normalizar (IMPORTANTE!)
mean = X.mean(axis=0)
std = X.std(axis=0)
X_norm = (X - mean) / std

# 3. Treinar
kmeans = KMeans(k=3)
kmeans.fit(X_norm)

# 4. Ver resultados
print(f"Labels: {kmeans.labels}")
print(f"Centroides: {kmeans.centroids}")
```

## Fazer Predições

```python
# Novos dados (normalizar com mesmos parâmetros!)
novos_dados = np.array([[1, 2], [3, 4]])
novos_dados_norm = (novos_dados - mean) / std

# Predizer
clusters = kmeans.predict(novos_dados_norm)
print(f"Clusters: {clusters}")
```

## Exemplos Disponíveis

| Arquivo | O que faz |
|---------|-----------|
| `exemplo_simples.py` | 🟢 **Comece aqui!** Exemplo básico |
| `kmeans.py` | Demonstração completa com tudo |
| `comparacao_k.py` | Compara diferentes valores de K |
| `exemplo_dados_proprios.py` | Tutorial para usar seus dados |

## Parâmetros Principais

```python
KMeans(
    k=3,                    # Número de clusters
    max_iterations=100,     # Máximo de iterações
    tolerance=1e-4          # Critério de parada
)
```

## Métodos Úteis

```python
kmeans.fit(X)                        # Treinar o modelo
kmeans.predict(X)                    # Predizer clusters
kmeans.plot_clusters(X)              # Visualizar (apenas 2D)
kmeans.plot_evolution(X)             # Ver evolução do algoritmo
kmeans.calculate_inertia(X)          # Calcular inércia (qualidade)
```

## Dicas Importantes

✅ **SEMPRE normalize seus dados** quando features têm escalas diferentes  
✅ Execute múltiplas vezes (K-Means é sensível à inicialização)  
✅ Use o método do cotovelo para escolher K  
✅ Visualize os resultados para validar  

❌ Não use K muito grande (overfitting)  
❌ Não esqueça de normalizar novos dados da mesma forma  

## Problemas Comuns

**Erro: "O modelo precisa ser treinado..."**  
→ Você precisa chamar `.fit(X)` antes de `.predict()`

**Clusters estranhos**  
→ Normalize os dados! Features com escalas diferentes dominam o algoritmo

**Resultados diferentes a cada execução**  
→ Normal! Use `np.random.seed(42)` para reprodutibilidade

**Visualização não funciona**  
→ Só funciona para dados 2D. Use PCA para reduzir dimensionalidade

## Próximos Passos

1. ✅ Execute `python exemplo_simples.py`
2. 📖 Leia `teoria_kmeans.md` para entender a teoria
3. 🔬 Teste com seus próprios dados usando `exemplo_dados_proprios.py`
4. 🎓 Experimente os outros exemplos

## Recursos Adicionais

- **teoria_kmeans.md**: Explicação matemática completa
- **README.md**: Documentação detalhada
- Código em **kmeans.py**: Totalmente comentado

## Precisa de Ajuda?

O código está totalmente comentado! Leia os arquivos `.py` para entender cada passo.

---

**Boa sorte com seus projetos de clustering! 🎯📊**

