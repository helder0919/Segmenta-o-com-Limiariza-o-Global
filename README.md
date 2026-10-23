# Projeto de Segmentação de Objetos com Limiarização e Otsu

## Descrição

Este projeto tem como objetivo desenvolver um pipeline de Processamento Digital de Imagens (PDI) para segmentar automaticamente objetos de interesse em imagens com diferentes níveis de contraste, utilizando técnicas de limiarização global, limiarização adaptativa e o método de Otsu.

A segmentação é uma etapa fundamental em visão computacional, pois permite separar o primeiro plano do fundo, isolando regiões relevantes para análise, classificação e extração de características.

O sistema será implementado em Python, com suporte das bibliotecas OpenCV e scikit-image, e testado utilizando o dataset Weizman Horse Dataset, que contém imagens de cavalos em cenários naturais, permitindo avaliar a eficácia do método em segmentação de objetos não rígidos.

---

## Objetivo Geral

Implementar uma solução automatizada de segmentação de objetos que permita:

- separar o objeto de interesse do fundo;
- lidar com imagens de diferentes contrastes;
- comparar técnicas de limiarização global, adaptativa e Otsu;
- gerar máscaras binárias úteis para análise morfológica e extração de regiões de interesse.

---

## Objetivos Específicos

- Converter imagens RGB para escala de cinza;
- aplicar filtros de pré-processamento para reduzir ruído;
- calcular limiares por métodos globais e adaptativos;
- utilizar Otsu como estimativa automática do limiar ideal;
- comparar visualmente e quantitativamente as máscaras produzidas;
- avaliar o desempenho em imagens com variação de iluminação e contraste;
- documentar o pipeline em um projeto reproduzível.

---

## Fundamentação Teórica

### 1. Limiarização Global

A limiarização global utiliza um único valor de corte T para classificar todos os pixels da imagem.

Se I(x, y) é a intensidade do pixel e g(x, y) é o valor binário final:

- se I(x, y) >= T, então o pixel pertence ao objeto/foreground;
- caso contrário, o pixel pertence ao fundo/background.

Esse método é simples e rápido, mas depende muito da qualidade do contraste e da escolha adequada do limiar.

### 2. Limiarização Adaptativa

A limiarização adaptativa calcula um limiar diferente para regiões locais da imagem, em vez de usar um único valor para toda a imagem. Isso é útil quando há variações de iluminação ou contraste em diferentes regiões da imagem.

### 3. Método de Otsu

O método de Otsu determina automaticamente o melhor valor de limiar, minimizando a variância dentro das classes de pixels e maximizando a separação entre o fundo e o objeto.

Ele é particularmente eficiente quando o histograma da imagem apresenta duas classes principais bem definidas, como em imagens com fundo uniforme e objeto contrastante.

---

## Pipeline Proposto

O projeto seguirá um fluxo típico de segmentação:

1. Leitura da imagem;
2. Conversão para escala de cinza;
3. Pré-processamento (filtro Gaussiano, mediana, equalização de histograma);
4. Aplicação da limiarização global;
5. Aplicação da limiarização adaptativa;
6. Aplicação do limiar de Otsu;
7. Pós-processamento morfológico (abertura, fechamento, remoção de ruído);
8. Extração de contornos e regiões de interesse;
9. Comparação dos resultados;
10. Análise final da qualidade da segmentação.

---

## Tecnologias

- Python
- OpenCV
- scikit-image
- NumPy
- Matplotlib
- Jupyter Notebook (opcional)

---

## Dataset

### Weizman Horse Dataset

O dataset utilizado será o Weizman Horse Dataset, amplamente conhecido em problemas de segmentação e detecção de objetos. Ele contém imagens de cavalos em cenários variados, sendo útil para avaliar o comportamento dos métodos de segmentação em objetos de forma complexa e não rigidamente definidos.

Objetivo com o dataset:

- avaliar a robustez da segmentação em imagens naturais;
- testar o impacto de diferentes contrates e iluminação;
- medir a qualidade da máscara gerada por cada método.

---

## Estrutura do Projeto

```text
projeto-segmentacao/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── preprocess.py
│   ├── thresholding.py
│   ├── otsu.py
│   ├── morphology.py
│   ├── metrics.py
│   └── pipeline.py
├── results/
│   ├── masks/
│   └── plots/
├── requirements.txt
├── README.md
└── main.py
```

---

## Funcionalidades Esperadas

- Segmentação global por limiar fixo;
- Segmentação adaptativa por vizinhança local;
- Cálculo automático do limiar com Otsu;
- Aplicação de filtros para redução de ruído;
- Operações morfológicas para refinamento;
- Extração de contornos e bounding boxes;
- Comparação visual entre métodos;
- Geração de máscaras binárias e relatórios de análise.

---

## Métricas de Avaliação

Para avaliar a qualidade da segmentação, podem ser utilizadas métricas como:

- precisão;
- recall;
- F1-score;
- IoU (Intersection over Union);
- taxa de acurácia;
- análise visual da máscara sobreposta à imagem original.

Se houver ground truth disponível, o desempenho pode ser medido com maior rigor; caso contrário, a comparação pode ser feita qualitativamente entre métodos.

---

## Requisitos

### Ambiente

- Python 3.9+
- pip
- ambiente virtual recomendado

### Dependências

```bash
pip install opencv-python scikit-image numpy matplotlib
```

---

## Instalação

1. Clone o repositório:

```bash
git clone https://github.com/seu-usuario/projeto-segmentacao.git
cd projeto-segmentacao
```

2. Crie um ambiente virtual:

```bash
python -m venv venv
source venv/bin/activate
```

3. Instale as dependências:

```bash
pip install -r requirements.txt
```

---

## Como Executar

```bash
python main.py
```

O script pode:

- carregar uma imagem do dataset;
- aplicar os métodos de segmentação;
- salvar as máscaras geradas em `results/masks`;
- exibir comparação das imagens processadas.

---

## Exemplo de Fluxo de Uso

```python
import cv2
import numpy as np
from src.preprocess import preprocess_image
from src.thresholding import global_threshold, adaptive_threshold
from src.otsu import otsu_threshold

image = cv2.imread('data/raw/horse.jpg', cv2.IMREAD_COLOR)
processed = preprocess_image(image)

mask_global = global_threshold(processed, threshold=120)
mask_adaptive = adaptive_threshold(processed)
mask_otsu = otsu_threshold(processed)
```

---

## Resultados Esperados

A saída do sistema deve incluir:

- imagem original;
- imagem em escala de cinza;
- máscara por limiar global;
- máscara por limiar adaptativo;
- máscara por Otsu;
- comparação visual dos resultados;
- quantidade e área dos objetos segmentados, quando aplicável.

---

## Aplicações Possíveis

- inspeção visual industrial;
- detecção automática de objetos;
- segmentação de estruturas em imagens médicas;
- análise de documentos e texto;
- processamento de imagens de satélite;
- estudos acadêmicos em visão computacional.

---

## Contribuição

Contribuições são bem-vindas. Para colaborar:

1. faça um fork do projeto;
2. crie uma branch para sua funcionalidade;
3. implemente as alterações;
4. envie um pull request com descrição clara do problema resolvido.

---

## Licença

Este projeto está sob licença MIT. Consulte o arquivo LICENSE para mais detalhes.

---

## Autor

Nome do autor / equipe responsável pelo desenvolvimento do projeto.

---

## Observações Finais

Este projeto é uma excelente base para estudos acadêmicos e aplicações práticas em visão computacional. A combinação de técnicas simples, como limiarização global e Otsu, com refinamentos morfológicos e análise de resultados, permite construir um pipeline funcional e didático, além de servir como ponto de partida para soluções mais avançadas, como segmentação adaptativa, watershed e redes neurais.
