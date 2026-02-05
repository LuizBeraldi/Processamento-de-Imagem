import cv2
import numpy as np

def segmentar_caracteres(img_placa):
    """
    Segmenta caracteres individuais da placa usando componentes conexos
    
    - Binarização com Otsu
    - Morfologia para limpeza
    - Rotulação de componentes conexos
    - Filtragem por tamanho e proporção
    - Ordenação espacial (esquerda para direita)
    """
    
    if img_placa is None or img_placa.size == 0:
        return []
    
    # Garante que está em escala de cinza
    if len(img_placa.shape) == 3:
        cinza = cv2.cvtColor(img_placa, cv2.COLOR_BGR2GRAY)
    else:
        cinza = img_placa.copy()
    
    # Binarização com Otsu
    _, binaria = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Morfologia para remover ruído pequeno
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    limpa = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel)
    
    # Rotulação de componentes conexos
    num_rotulos, rotulos, stats, centroides = cv2.connectedComponentsWithStats(limpa, connectivity=8)
    
    h_placa, w_placa = cinza.shape
    
    # Critérios de filtragem (ajustados para caracteres de placa)
    h_min = h_placa * 0.3  # Pelo menos 30% da altura da placa
    h_max = h_placa * 0.9  # No máximo 90% da altura
    w_min = w_placa * 0.02  # Pelo menos 2% da largura
    w_max = w_placa * 0.15  # No máximo 15% da largura (para evitar junção)
    aspect_min = 0.2  # Proporção mínima (w/h)
    aspect_max = 1.0  # Proporção máxima (caracteres são mais altos que largos)
    
    caracteres = []
    
    for i in range(1, num_rotulos):  # Pula o background (rotulo 0)
        x, y, w, h, area = stats[i]
        
        # Filtra por tamanho
        if h < h_min or h > h_max:
            continue
        if w < w_min or w > w_max:
            continue
        
        # Filtra por proporção
        razao_aspecto = w / h if h > 0 else 0
        if razao_aspecto < aspect_min or razao_aspecto > aspect_max:
            continue
        
        # Filtra por área (remove componentes muito pequenos)
        if area < (h_placa * w_placa * 0.002):  # 0.2% da área da placa
            continue
        
        # Extrai o caractere
        img_char = limpa[y:y+h, x:x+w]
        
        # Normaliza o tamanho do caractere (padding para ficar quadrado)
        char_normalizado = normalizar_caractere(img_char)
        
        caracteres.append((x, y, w, h, char_normalizado))
    
    # Ordena da esquerda para direita
    caracteres.sort(key=lambda c: c[0])
    
    print(f"  Caracteres segmentados: {len(caracteres)}")
    
    return caracteres

def normalizar_caractere(img_char, tam_alvo=(28, 28)): # Normaliza o caractere para tamanho padrão com padding
    h, w = img_char.shape
    
    # Calcula proporção para manter aspect ratio
    escala = min(tam_alvo[0] / w, tam_alvo[1] / h) * 0.8  # 80% do espaço
    
    nova_w = int(w * escala)
    nova_h = int(h * escala)
    
    # Redimensiona
    redim = cv2.resize(img_char, (nova_w, nova_h), interpolation=cv2.INTER_AREA)
    
    # Cria imagem com padding (centralizado)
    normalizado = np.zeros(tam_alvo, dtype=np.uint8)
    
    offset_y = (tam_alvo[1] - nova_h) // 2
    offset_x = (tam_alvo[0] - nova_w) // 2
    
    normalizado[offset_y:offset_y+nova_h, offset_x:offset_x+nova_w] = redim
    
    return normalizado

def visualizar_segmentacao(img_placa, caracteres, caminho_saida=None): # Visualiza a segmentação de caracteres
    if img_placa is None or not caracteres:
        return
    
    # Cria cópia colorida para desenhar
    if len(img_placa.shape) == 2:
        vis = cv2.cvtColor(img_placa, cv2.COLOR_GRAY2BGR)
    else:
        vis = img_placa.copy()
    
    # Desenha retângulos em cada caractere
    for i, (x, y, w, h, _) in enumerate(caracteres):
        cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(vis, str(i+1), (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, (0, 255, 0), 1)
    
    if caminho_saida:
        cv2.imwrite(caminho_saida, vis)
    
    return vis