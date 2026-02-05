import cv2
import numpy as np
import pytesseract
import re
from collections import Counter

def redimensionar_para_ocr(img, altura_alvo=50):
    """
    Redimensiona imagem para altura ideal do Tesseract (alt_alvo)
    """
    
    h, w = img.shape[:2]
    if h == 0:
        return img
    
    escala = altura_alvo / h
    nova_w = int(w * escala)
    nova_h = int(h * escala)
    
    if escala > 1:
        redim = cv2.resize(img, (nova_w, nova_h), interpolation=cv2.INTER_CUBIC)
    else:
        redim = cv2.resize(img, (nova_w, nova_h), interpolation=cv2.INTER_AREA)
    
    return redim

def limpar_texto_placa(texto):
    """
    Limpa e valida texto de placa brasileira
    """
    
    texto = re.sub(r'[^A-Z0-9]', '', texto.upper())
    
    if len(texto) < 6:
        return ""
    
    # Valida padrão com 7 caracteres
    if len(texto) == 7:
        if texto[:3].isalpha() and texto[3:].isdigit():
            return texto
        if texto[:3].isalpha() and texto[3].isdigit() and texto[4].isalpha() and texto[5:].isdigit():
            return texto
    
    # Aceita 6 caracteres (pode ter faltado um)
    if len(texto) == 6:
        if texto[:3].isalpha() and texto[3:].isdigit():
            return texto
    
    # Busca padrão válido dentro de texto maior
    if len(texto) >= 7:
        for i in range(len(texto) - 6):
            substr = texto[i:i+7]
            if substr[:3].isalpha() and substr[3:].isdigit():
                return substr
            if substr[:3].isalpha() and substr[3].isdigit() and substr[4].isalpha() and substr[5:].isdigit():
                return substr
    
    return texto

def extrair_texto_de_chars(caracteres, img_placa, recorte_original=None):
    """
    Reconhece texto usando OCR em cada caractere segmentado
    """
    
    if not caracteres:
        # Fallback: tenta OCR na imagem completa
        print("  Nenhum caractere segmentado, usando OCR na placa inteira")
        return extrair_texto_placa_inteira(img_placa, recorte_original)
    
    # Configuração otimizada do Tesseract para caracteres individuais
    # PSM 10: trata imagem como caractere único
    config = r'--oem 3 --psm 10 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    
    chars_reconhecidos = []
    
    for i, (x, y, w, h, img_char) in enumerate(caracteres):
        try:
            # Inverte se necessário (caracteres devem ser brancos em fundo preto para Tesseract)
            if np.mean(img_char) > 127:
                img_char = cv2.bitwise_not(img_char)
            
            # Redimensiona para tamanho ideal
            redim = redimensionar_para_ocr(img_char, altura_alvo=40)
            
            # OCR
            texto = pytesseract.image_to_string(redim, lang='eng', config=config)
            char = texto.strip().upper()
            
            # Remove caracteres inválidos
            char = re.sub(r'[^A-Z0-9]', '', char)
            
            if char:
                chars_reconhecidos.append(char[0])  # Pega primeiro caractere válido
            else:
                chars_reconhecidos.append('?')  # Marca como não reconhecido
                
        except Exception as e:
            chars_reconhecidos.append('?')
    
    # Monta string final
    resultado = ''.join(chars_reconhecidos)
    
    # Remove '?' no início/fim
    resultado = resultado.strip('?')
    
    # Valida e limpa
    limpo = limpar_texto_placa(resultado)
    
    if len(limpo) >= 6:
        print(f"  OCR (por caractere): {limpo}")
        return limpo
    else:
        # Se falhou, tenta fallback com placa inteira
        print(f"  OCR por caractere falhou ({resultado}), tentando placa inteira...")
        return extrair_texto_placa_inteira(img_placa, recorte_original)

def extrair_texto_placa_inteira(img_placa, recorte_original=None):
    """
    Fallback: OCR na placa inteira (usado quando a segmentação de caracteres falha)
    """
    
    redim = redimensionar_para_ocr(img_placa, altura_alvo=50)
    
    configs = [
        r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
        r'--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
        r'--oem 1 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
    ]
    
    resultados = []
    
    for config in configs:
        try:
            texto = pytesseract.image_to_string(redim, lang='eng', config=config)
            limpo = limpar_texto_placa(texto)
            if len(limpo) >= 6:
                resultados.append(limpo)
        except:
            pass
    
    # Tenta com imagem original colorida
    if recorte_original is not None:
        try:
            original_cinza = cv2.cvtColor(recorte_original, cv2.COLOR_BGR2GRAY) if len(recorte_original.shape) == 3 else recorte_original
            original_redim = redimensionar_para_ocr(original_cinza, altura_alvo=50)
            
            texto = pytesseract.image_to_string(original_redim, lang='eng', config=configs[0])
            limpo = limpar_texto_placa(texto)
            if len(limpo) >= 6:
                resultados.append(limpo)
            
            invertida = cv2.bitwise_not(original_redim)
            texto = pytesseract.image_to_string(invertida, lang='eng', config=configs[0])
            limpo = limpar_texto_placa(texto)
            if len(limpo) >= 6:
                resultados.append(limpo)
        except:
            pass
    
    if resultados:
        # Prioriza resultados com 7 caracteres
        resultados_7 = [r for r in resultados if len(r) == 7]
        if resultados_7:
            contador = Counter(resultados_7)
            melhor = contador.most_common(1)[0][0]
            print(f"  OCR (placa inteira): {melhor}")
            return melhor
        
        contador = Counter(resultados)
        melhor = contador.most_common(1)[0][0]
        print(f"  OCR (placa inteira): {melhor}")
        return melhor
    else:
        print(f"  Nenhum texto reconhecido")
        return ""