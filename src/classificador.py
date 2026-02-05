import cv2
import numpy as np

def classificar_tipo_placa(img_placa):
    """
    Classifica a placa como Antiga (ABC1234) ou Mercosul (ABC1D23)
    
    Critérios utilizados:
    - Análise de cor HSV (Mercosul tem faixa azul)
    - Razão largura/altura (Mercosul é mais quadrada)
    """
    
    if img_placa is None or img_placa.size == 0:
        return "DESCONHECIDA"
    
    h, w = img_placa.shape[:2]
    
    # Critério 1: Razão largura/altura (r_l_a)
    # Antiga: ~2.2-2.5 (mais retangular)
    # Mercosul: ~2.0-2.2 (mais quadrada)
    r_l_a = w / h if h > 0 else 0
    
    # Critério 2: Análise de cor (procura por azul do Mercosul)
    hsv = cv2.cvtColor(img_placa, cv2.COLOR_BGR2HSV)
    
    # Máscara para detectar azul (faixa superior do Mercosul)
    azul_inf = np.array([100, 50, 50])
    azul_sup = np.array([130, 255, 255])
    mascara_azul = cv2.inRange(hsv, azul_inf, azul_sup)
    
    # Calcula percentual de pixels azuis
    perc_azul = (np.sum(mascara_azul > 0) / mascara_azul.size) * 100
    
    # Critério 3: Região superior (30% superior deve ter mais azul no Mercosul)
    regiao_topo = mascara_azul[:int(h*0.3), :]
    perc_azul_topo = (np.sum(regiao_topo > 0) / regiao_topo.size) * 100 if regiao_topo.size > 0 else 0
    
    # Decisão baseada nos critérios
    pontos_mercosul = 0
    pontos_antiga = 0
    
    # Avalia razão de aspecto
    if 1.9 <= r_l_a <= 2.2:
        pontos_mercosul += 1
    elif 2.2 < r_l_a <= 2.6:
        pontos_antiga += 1
    
    # Avalia presença de azul
    if perc_azul > 3 or perc_azul_topo > 8:
        pontos_mercosul += 2  # Peso maior para cor
    else:
        pontos_antiga += 1
    
    # Decisão final
    tipo_placa = "MERCOSUL" if pontos_mercosul > pontos_antiga else "ANTIGA"
    
    confianca = max(pontos_mercosul, pontos_antiga) / 3.0 * 100
    
    print(f"  Classificação: {tipo_placa}")
    print(f"    - Razão W/H: {r_l_a:.2f}")
    print(f"    - Azul: {perc_azul:.1f}% (topo: {perc_azul_topo:.1f}%)")
    print(f"    - Confiança: {confianca:.0f}%")
    
    return tipo_placa