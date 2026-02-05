import cv2
import numpy as np
from extracao import extrair_texto_de_chars
from segmentacao_char import segmentar_caracteres, visualizar_segmentacao
from classificador import classificar_tipo_placa

def aplicar_filtros_borda(img):
    """
    Aplica filtro Canny para detecção de bordas
    Realça as bordas da placa que geralmente possui contornos bem definidos e contraste com o fundo
    """
    
    cannied = cv2.Canny(img, 30, 200)
    return cannied

def encontrar_contorno_placa(img):
    """
    Encontra contornos e identifica a região da placa
    
    - Detecção de contornos hierárquicos
    - Aproximação poligonal de Douglas-Peucker
    - Filtragem por forma (quadrilátero)
    - Ordenação por área (maior primeiro)
    """
    
    contornos, _ = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contornos = sorted(contornos, key=cv2.contourArea, reverse=True)[:10]
    
    for contorno in contornos:
        perimetro = cv2.arcLength(contorno, True)
        aprox = cv2.approxPolyDP(contorno, 0.018 * perimetro, True)
        
        if len(aprox) == 4:
            return aprox
        
    return None

def ajustar_placa(placa_img):
    """
    Aplica pré-processamento morfológico na região da placa
    
    - Binarização com Otsu (limiarização automática)
    - Operações morfológicas: closing, opening, dilatação, erosão
    """
    
    _, limiarizada = cv2.threshold(placa_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    img_closing = cv2.morphologyEx(limiarizada, cv2.MORPH_CLOSE, kernel)
    img_opening = cv2.morphologyEx(img_closing, cv2.MORPH_OPEN, kernel)
    img_dilatada = cv2.dilate(img_opening, kernel, iterations=1)
    img_erodida = cv2.erode(img_dilatada, kernel, iterations=1)
    
    return img_erodida

def recortar_placa(img, contorno):
    """
    Extrai a região de interesse (ROI) da placa
    
    Máscara com contornos e bounding box (isola apenas a região da placa para processamento)
    """
    
    mascara = np.zeros(img.shape, np.uint8)
    cv2.drawContours(mascara, [contorno], 0, 255, -1)
    (x, y, w, h) = cv2.boundingRect(contorno)
    recorte = img[y:y+h, x:x+w]
    return recorte, (x, y, w, h)

def detectar(img_proc, img_original, nome, mostrar_passos=False):
    """
    Pipeline completo de detecção e reconhecimento
    """
    
    # Aplica filtros (detecção de bordas)
    img_filtrada = aplicar_filtros_borda(img_proc)
    
    # Encontra contornos da placa
    contorno_placa = encontrar_contorno_placa(img_filtrada)
    
    resultado = {
        'texto': "",
        'caixa': None,
        'tipo_placa': "DESCONHECIDA",
        'num_chars': 0
    }
    
    if contorno_placa is not None:
        # Extrai região da placa
        recorte, caixa = recortar_placa(img_original, contorno_placa)
        recorte_filtrado, _ = recortar_placa(img_proc, contorno_placa)
        
        resultado['caixa'] = caixa
        
        # Ajusta a placa (morfologia)
        img_ajustada = ajustar_placa(recorte_filtrado)
        
        # Classifica tipo de placa (ANTIGA vs MERCOSUL)
        tipo_placa = classificar_tipo_placa(recorte)
        resultado['tipo_placa'] = tipo_placa
        
        # Segmenta caracteres
        caracteres = segmentar_caracteres(img_ajustada)
        resultado['num_chars'] = len(caracteres)
        
        # Salva visualização da segmentação
        if mostrar_passos and caracteres:
            caminho_vis = f"../out/segmentacao/{nome}_segmentacao.jpg"
            visualizar_segmentacao(img_ajustada, caracteres, caminho_vis)
        
        # Reconhece texto usando OCR nos caracteres segmentados
        texto_reconhecido = extrair_texto_de_chars(caracteres, img_ajustada, recorte)
        resultado['texto'] = texto_reconhecido
        
        # Salva recorte da placa
        cv2.imwrite(f"../out/placas/{nome}_placa_recortada.jpg", recorte)
        
        # Salva versão ajustada/binarizada
        cv2.imwrite(f"../out/placas/{nome}_placa_ajustada.jpg", img_ajustada)
        
        if mostrar_passos:
            cv2.imshow('Placa Detectada', recorte)
            cv2.imshow('Placa Ajustada', img_ajustada)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    
    return resultado