# Sistema de Reconhecimento de Placas Veiculares

**Trabalho de PDI - UEL**

## Descrição

Pipeline completo de reconhecimento automático de placas veiculares brasileiras (formatos Antigo e Mercosul) usando técnicas clássicas de PDI.

## Funcionalidades Implementadas

### Requisitos Atendidos

- **[A] Conjunto de Dados**: Sistema de anotações com bounding boxes (formato JSON)
- **[B] Pré-processamento**: Filtros gaussiano e bilateral para redução de ruído
- **[C] Detecção da Placa**: Segmentação por detecção de bordas (Canny) e contornos
- **[D] Classificação**: Identifica placas Antigas vs Mercosul usando análise de cor HSV e geometria
- **[E] Segmentação de Caracteres**: Componentes conexos com filtros morfológicos
- **[F] OCR**: Tesseract aplicado em caracteres segmentados individualmente
- **[G] Métricas**: IoU, acurácia por caractere, taxa de detecção e sucesso geral

## Dependências

### Requisitos

- Python 3.7+
- OpenCV (cv2) - versão 4.5+
- NumPy
- Pytesseract
- Tesseract OCR (instalado no sistema)

### Instalação

```bash
Bibliotecas Python
pip install opencv-python numpy pytesseract

Tesseract OCR
sudo apt-get install tesseract-ocr
```

## Estrutura de Diretórios

```
projeto/
├── src/
│   ├── main.py                  # Pipeline principal
│   ├── pre_processamento.py        # Pré-processamento (filtros)
│   ├── detecccao.py             # Detecção e extração da placa
│   ├── classificador.py      # Classificação Antiga/Mercosul
│   ├── segmentacao_char.py     # Segmentação de caracteres
│   ├── extracao.py               # OCR
│   ├── metricas.py               # Cálculo de métricas
|   └── cores.py               # Cores para o terminal
├── imagens/                      # Imagens de entrada
├── anotacoes.json             # Anotações do dataset (ground truth)
└── out/                         # Saídas geradas
    ├── pre_processadas/            # Imagens pré-processadas
    ├── placas/                  # Placas recortadas
    ├── segmentacao/           # Visualização da segmentação (Tem que estar True no mostrar_passos na main)
    └── relatorios/                # Relatórios de métricas
```

## Como Executar

### 1. Preparar Dataset

1. Coloque as imagens na pasta `imagens/`
2. Rode o código criar_anotacoes.py, ao fim irá criar o arquivo `anotacoes.json` com as anotações:

```json
{
  "anotacoes": [
    {
      "nome_arq": "p1.jpg",
      "texto_placa": "ABC1234",
      "tipo_placa": "ANTIGA",
      "bounding_box": {
        "x": 150,
        "y": 200,
        "w": 180,
        "h": 80
      }
    }
  ]
}
```

**Importante**: As coordenadas da bounding box devem ser medidas manualmente ou usando uma ferramenta de anotação.

### 2. Executar o Sistema

```bash
cd src/
python main.py
```

### 3. Resultados

O sistema irá:
- Processar todas as imagens
- Salvar resultados intermediários em `out/`
- Calcular métricas (IoU, acurácia)
- Gerar relatórios em `out/relatorios/`

## Métricas Calculadas

### Detecção da ROI
- **IoU (Intersection over Union)**: Medida de sobreposição entre bbox detectada e ground truth
- **Taxa de Detecção**: Percentual de placas detectadas com IoU ≥ 0.5
- **IoU Médio**: Média de IoU em todas as detecções

### OCR
- **Acurácia por Caractere**: Percentual de caracteres corretos na posição correta
- **Acurácia de Placa Completa**: Percentual de placas reconhecidas exatamente
- **Match Exato**: Conta de placas 100% corretas

### Geral
- **Taxa de Sucesso Geral**: (Detectou corretamente E reconheceu corretamente) / Total

## Técnicas de PDI Utilizadas

### B. Pré-processamento
- **Filtro Gaussiano**: Redução de ruído (kernel 3x3)
- **Filtro Bilateral**: Preserva bordas enquanto suaviza (σ=75)
- **Conversão para Escala de Cinza**: Simplificação do processamento

### C. Detecção
- **Canny Edge Detection**: Detecção de bordas (thresholds: 30, 200)
- **Detecção de Contornos**: Hierarquia de contornos (RETR_TREE)
- **Aproximação Poligonal**: Douglas-Peucker (ε=0.018 × perímetro)
- **Filtro por Forma**: Busca quadriláteros (4 vértices)

### D. Classificação
- **Conversão HSV**: Análise de espaço de cor
- **Detecção de Azul**: Identifica faixa azul do Mercosul ([100-130] em H)
- **Análise Geométrica**: Razão largura/altura (Antiga: 2.2-2.5, Mercosul: 2.0-2.2)

### E. Segmentação de Caracteres
- **Binarização Otsu**: Limiarização automática
- **Morfologia Matemática**: Opening/Closing para limpeza
- **Componentes Conexos**: Rotulação (8-conectividade)
- **Filtros por Tamanho e Proporção**: Remove ruído e agrupa caracteres

### F. OCR
- **Tesseract**: Motor OCR com whitelist (A-Z, 0-9)
- **PSM 10**: Page Segmentation Mode para caractere único
- **Múltiplas Tentativas**: Vários modos (PSM 7, 8, 10)
- **Validação de Padrões**: Regex para formatos brasileiros

## Saídas Geradas

### Arquivos
- `out/pre_processadas/`: Imagens após filtros
- `out/placas/`: Placas recortadas e binarizadas
- `out/segmentacao/`: Visualização dos caracteres segmentados
- `out/relatorios/relatorio_metricas.json`: Métricas em JSON
- `out/relatorios/relatorio_detalhado.txt`: Relatório detalhado

## Configurações Ajustáveis

### `deteccao.py`
- `cv2.Canny(img, 30, 200)`: Thresholds de Canny
- `cv2.approxPolyDP(contour, 0.018 * perimeter, True)`: Precisão da aproximação

### `segmentacao_char.py`
- `min_height = h_plate * 0.3`: Altura mínima do caractere
- `max_aspect = 1.0`: Proporção máxima w/h

### `extracao.py`
- `target_height=50`: Altura ideal para OCR (Tesseract)
- `config = '--oem 3 --psm 10'`: Modos do Tesseract

### `metricas.py`
- `iou_threshold = 0.5`: Threshold para considerar detecção bem-sucedida

## IV. Análise de Erros e Limitações (PDI Clássico)

O desempenho do sistema é sensível às condições de entrada:

1.  **Vulnerabilidade à Iluminação:** Canny e Otsu falham sob luz extrema, comprometendo a detecção e segmentação.
2.  **Erros de Detecção:** O filtro de contornos pode ser enganado por bordas no fundo (faróis, grades), levando a falsos positivos (ROI incorreta). Ângulos acentuados da placa não são corrigidos, reduzindo o IoU.
3.  **Falhas de Segmentação (OCR):** Componentes conexos são sensíveis, sujeira pode unir caracteres. Mesmo com filtros, isso impacta diretamente a precisão do OCR (PSM 10) e o Match Exato.