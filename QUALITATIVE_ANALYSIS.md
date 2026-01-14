# Análise Qualitativa - BrainPromptGAT

Este documento descreve os dados qualitativos gerados pelo projeto BrainPromptGAT e como utilizá-los no artigo.

## O que são Dados Qualitativos?

Em trabalhos de GNNs aplicados à neuroimagem, dados qualitativos são **visualizações e análises interpretáveis** que ajudam a entender:
- **Quais regiões cerebrais (ROIs) são mais importantes** para a classificação
- **Quais conexões funcionais** o modelo aprendeu como relevantes
- **Como o modelo "pensa"** ao fazer predições (interpretabilidade)
- **Consistência** dos padrões aprendidos entre diferentes folds/sites

## Dados Qualitativos Gerados

### 1. Heatmaps da Máscara Global Aprendida

**O que é:** Visualização da máscara global de adjacência (116×116) como heatmap colorido.

**Por que é importante:** Mostra quais conexões ROI-ROI o modelo aprendeu como estruturalmente relevantes. Valores altos (amarelo/vermelho) indicam conexões que o modelo considera importantes para filtrar ruído e focar em padrões discriminativos.

**Arquivo gerado:** `mask_fold{N}.png`, `mask_average.png`

**Como usar no artigo:**
- Figura mostrando a máscara média (todos os folds)
- Comparação entre máscaras de diferentes épocas (evolução)
- Análise de padrões simétricos e regiões concentradas

### 2. Heatmaps de Pesos de Atenção GAT

**O que é:** Visualização dos coeficientes de atenção α_ij aprendidos pelas camadas GAT.

**Por que é importante:** Identifica quais conexões recebem mais atenção durante a propagação de informação no grafo. Diferentes heads podem capturar padrões distintos.

**Arquivo gerado:** `attention_fold{N}.png`, `attention_per_head_fold{N}.png`

**Como usar no artigo:**
- Figura mostrando atenção por head (validar diversidade)
- Comparação entre primeira e segunda camada GAT
- Análise de padrões de atenção esparsa (validar eficácia do Attention Entropy Loss)

### 3. Ranking de ROIs Mais Importantes

**O que é:** Tabela/lista dos top-K ROIs com maior peso de atenção no pooling global.

**Por que é importante:** Identifica regiões cerebrais mais relevantes para classificação TEA vs. controle. Permite validação com literatura neurocientífica.

**Arquivo gerado:** `roi_ranking.csv` ou `roi_ranking.txt`

**Como usar no artigo:**
- Tabela com top-10 ou top-20 ROIs
- Discussão sobre consistência com biomarcadores conhecidos de TEA
- Análise de estabilidade entre folds

### 4. Visualização de Subgrafos

**O que é:** Grafo mostrando apenas as top-K conexões mais importantes (arestas com maior atenção/máscara).

**Por que é importante:** Mostra padrões de conectividade que o modelo considera discriminativos. Facilita interpretação visual da estrutura aprendida.

**Arquivo gerado:** `subgraph_top_connections.png`

**Como usar no artigo:**
- Figura mostrando subgrafo das top-50 conexões
- Análise de hubs (ROIs com muitas conexões importantes)
- Comparação entre classes (TEA vs. Controle) se possível

### 5. Análise de Estabilidade entre Folds

**O que é:** Métricas de consistência do ranking de ROIs entre diferentes folds de cross-validation.

**Por que é importante:** Valida que os ROIs identificados são consistentes e não dependem do split específico dos dados.

**Métricas:**
- **Correlação de Spearman:** Mede similaridade entre rankings (0-1, maior = mais consistente)
- **Overlap Top-10:** Percentual de ROIs que aparecem no top-10 em múltiplos folds

**Arquivo gerado:** `stability_report.txt`

**Como usar no artigo:**
- Tabela ou texto reportando correlação média e desvio padrão
- Discussão sobre robustez do modelo

### 6. Evolução da Máscara ao Longo do Treinamento

**O que é:** Sequência de heatmaps mostrando como a máscara global muda durante o treinamento.

**Por que é importante:** Mostra convergência e estabilidade do aprendizado. Identifica se a máscara estabiliza ou continua mudando.

**Arquivo gerado:** `mask_evolution.png`

**Como usar no artigo:**
- Figura mostrando máscaras em épocas 0, 25, 50, 75, 100 (exemplo)
- Análise de convergência

## Como Gerar os Dados Qualitativos

### Pré-requisitos

```bash
pip install matplotlib seaborn pandas scipy networkx
```

### Comando Básico

```bash
# Analisar todos os folds de um site
python generate_qualitative_analysis.py --site UCLA

# Analisar fold específico
python generate_qualitative_analysis.py --site UCLA --fold 1

# Especificar diretório de modelos
python generate_qualitative_analysis.py --site UCLA --model_dir ./gnn_baseline_model/UCLA/15_site/

# Ajustar número de ROIs/arestas
python generate_qualitative_analysis.py --site UCLA --top_k_rois 30 --top_k_edges 100
```

### Parâmetros

- `--site`: Site a analisar (NYU, UCLA, UM, USM, etc.)
- `--model_dir`: Diretório contendo checkpoints (padrão: `./gnn_baseline_model/{site}/15_site/`)
- `--fold`: Fold específico (padrão: todos)
- `--epoch`: Época específica (padrão: melhor modelo)
- `--output_dir`: Diretório de saída (padrão: `./qualitative_analysis/{site}/`)
- `--top_k_rois`: Número de ROIs no ranking (padrão: 20)
- `--top_k_edges`: Número de arestas no subgrafo (padrão: 50)

### Estrutura de Saída

```
qualitative_analysis/
└── {SITE}/
    ├── mask_fold1.png
    ├── mask_fold2.png
    ├── ...
    ├── mask_average.png
    ├── mask_evolution.png
    ├── attention_fold1.png
    ├── attention_per_head_fold1.png
    ├── ...
    ├── subgraph_top_connections.png
    ├── roi_ranking.csv
    └── stability_report.txt
```

## Exemplo de Seção no Artigo

```latex
\subsection{Análise Qualitativa e Interpretabilidade}

Para avaliar a interpretabilidade do modelo, analisamos os padrões de atenção aprendidos e a máscara global de adjacência. A Figura~\ref{fig:mask_heatmap} mostra a máscara global aprendida (média entre 5 folds), onde valores mais altos (amarelo) indicam conexões ROI--ROI que o modelo considera mais relevantes para a classificação. Observamos que a máscara apresenta padrões simétricos e concentrados em regiões específicas, sugerindo que o modelo aprendeu a focar em subconjuntos de conexões funcionais.

A Figura~\ref{fig:attention_heads} apresenta os pesos de atenção para cada head da primeira camada GAT. Notamos que diferentes heads capturam padrões distintos de conectividade, validando a utilidade da arquitetura multi-head e a eficácia do Head Diversity Loss.

A Tabela~\ref{tab:top_rois} lista os 10 ROIs com maior peso de atenção no pooling global, calculados como média entre os 5 folds. Os ROIs identificados incluem regiões frequentemente associadas ao TEA na literatura, como o córtex pré-frontal (ROI_001, ROI_002) e regiões temporais (ROI_045, ROI_046).

A análise de estabilidade entre folds revelou correlação de Spearman de $0.78 \pm 0.12$ e overlap top-10 de $0.72 \pm 0.15$, indicando consistência razoável dos padrões aprendidos.

[Inserir figuras e tabelas aqui]
```

## Comparação com Paper Original

O paper original do BrainPrompt (1562_paper.pdf) provavelmente apresenta:

1. **Visualizações de prompts aprendidos** (não aplicável ao nosso caso, pois removemos prompts textuais)
2. **Análise de similaridade entre sites** (para adaptação de domínio)
3. **Visualizações de máscaras/pesos aprendidos** (similar ao que geramos)

Nosso projeto foca em:
- **Máscara global de adjacência** (equivalente estrutural ao mask prompt do BrainPrompt)
- **Pesos de atenção GAT** (específico de GNNs, não presente no Transformer original)
- **Ranking de ROIs** (interpretabilidade específica de grafos)

## Dicas para o Artigo

1. **Use figuras de alta qualidade:** Salve com `dpi=300` para publicação
2. **Compare com literatura:** Relacione ROIs identificados com biomarcadores conhecidos de TEA
3. **Mostre estabilidade:** Destaque correlações entre folds para validar robustez
4. **Visualize evolução:** Mostre como a máscara converge durante treinamento
5. **Compare classes:** Se possível, mostre diferenças entre TEA e Controle

## Troubleshooting

### Erro: "No model files found"
- Verifique se os modelos foram salvos durante o treinamento (`--save_model=1`)
- Verifique o caminho `--model_dir`
- Modelos são salvos em: `./gnn_baseline_model/{SITE}/15_site/{FOLD}.pt`

### Erro: "NetworkX not installed"
- Instale: `pip install networkx`
- Ou remova a visualização de subgrafo (comentando a chamada)

### Erro: "CUDA out of memory"
- Use `--gpu 0` ou CPU
- Reduza o número de amostras no batch_data (linha ~280 do script)
