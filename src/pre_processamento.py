import cv2
import numpy as np

def aplicar_filtros_basicos(img): # Filtros para suavização e remoção de ruído
    gaussian = cv2.GaussianBlur(img, (3, 3), 0)
    # Filtro Bilateral mantém bordas enquanto suaviza a área plana
    return cv2.bilateralFilter(gaussian, 9, 75, 75)

def pre_processamento_img(img): # Pré-processamento completo da imagem de entrada (converte para escala de cinza e aplica filtros de suavização)
    img_cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_filtrada = aplicar_filtros_basicos(img_cinza) 
    return img_filtrada