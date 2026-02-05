import numpy as np
import json

def calcular_iou(caixa1, caixa2): # Calcula IoU entre duas bounding boxes
    if caixa1 is None or caixa2 is None:
        return 0.0
    
    x1, y1, w1, h1 = caixa1
    x2, y2, w2, h2 = caixa2
    
    # Converte para formato (x1, y1, x2, y2)
    caixa1_x2 = x1 + w1
    caixa1_y2 = y1 + h1
    caixa2_x2 = x2 + w2
    caixa2_y2 = y2 + h2
    
    # Calcula interseção
    x_inter1 = max(x1, x2)
    y_inter1 = max(y1, y2)
    x_inter2 = min(caixa1_x2, caixa2_x2)
    y_inter2 = min(caixa1_y2, caixa2_y2)
    
    # Área da interseção
    largura_inter = max(0, x_inter2 - x_inter1)
    altura_inter = max(0, y_inter2 - y_inter1)
    area_inter = largura_inter * altura_inter
    
    # Área de cada caixa
    area_caixa1 = w1 * h1
    area_caixa2 = w2 * h2
    
    # Área da união
    area_uniao = area_caixa1 + area_caixa2 - area_inter
    
    # IoU
    iou = area_inter / area_uniao if area_uniao > 0 else 0.0
    
    return iou

def calcular_acuracia_caractere(reconhecido, esperado): # Calcula acurácia por caractere
    if not reconhecido or not esperado:
        return {
            'chars_corretos': 0,
            'chars_totais': len(esperado) if esperado else 0,
            'acuracia': 0.0
        }
    
    # Normaliza
    rec = reconhecido.upper().strip()
    exp = esperado.upper().strip()
    
    # Conta caracteres corretos na posição correta
    correto = 0
    total = max(len(rec), len(exp))
    
    for i in range(min(len(rec), len(exp))):
        if rec[i] == exp[i]:
            correto += 1
    
    acuracia = (correto / total * 100) if total > 0 else 0.0
    
    return {
        'chars_corretos': correto,
        'chars_totais': total,
        'acuracia': acuracia
    }

def verificar_match_exato(reconhecido, esperado): # Verifica se a placa foi reconhecida exatamente
    if not reconhecido or not esperado:
        return False
    
    return reconhecido.upper().strip() == esperado.upper().strip()

class RastreadorMetricas: # Classe para rastrear métricas durante o processamento
    def __init__(self):
        self.resultados = []
        self.limiar_iou = 0.5
    
    def add_resultado(self, nome_img, caixa_detectada, caixa_gt, texto_reconhecido, texto_esperado, tipo_placa=None):
        # Calcula IoU
        iou = calcular_iou(caixa_detectada, caixa_gt) if caixa_detectada and caixa_gt else 0.0
        sucesso_deteccao = iou >= self.limiar_iou
        
        # Calcula acurácia de caracteres
        metricas_char = calcular_acuracia_caractere(texto_reconhecido, texto_esperado)
        
        # Verifica match exato
        match_exato = verificar_match_exato(texto_reconhecido, texto_esperado)
        
        resultado = {
            'imagem': nome_img,
            'deteccao': {
                'caixa_detectada': caixa_detectada,
                'caixa_gt': caixa_gt,
                'iou': iou,
                'sucesso': sucesso_deteccao
            },
            'ocr': {
                'reconhecido': texto_reconhecido,
                'esperado': texto_esperado,
                'char_acuracia': metricas_char['acuracia'],
                'chars_corretos': metricas_char['chars_corretos'],
                'total_chars': metricas_char['chars_totais'],
                'match_exato': match_exato
            },
            'tipo_placa': tipo_placa
        }
        
        self.resultados.append(resultado)
        return resultado
    
    def calcular_metricas_gerais(self): # Calcula métricas gerais do dataset
        if not self.resultados:
            return {}
        
        total = len(self.resultados)
        
        # Métricas de detecção
        sucessos_deteccao = sum(1 for r in self.resultados if r['deteccao']['sucesso'])
        media_iou = np.mean([r['deteccao']['iou'] for r in self.resultados])
        
        # Métricas de OCR (apenas das detectadas com sucesso)
        resultados_detectados = [r for r in self.resultados if r['deteccao']['sucesso']]
        
        if resultados_detectados:
            matches_exatos = sum(1 for r in resultados_detectados if r['ocr']['match_exato'])
            media_acuracia_char = np.mean([r['ocr']['char_acuracia'] for r in resultados_detectados])
            
            acuracia_ocr = (matches_exatos / len(resultados_detectados)) * 100
        else:
            matches_exatos = 0
            media_acuracia_char = 0.0
            acuracia_ocr = 0.0
        
        # Taxa de sucesso geral (detectou E reconheceu corretamente)
        sucesso_geral = sum(1 for r in self.resultados 
                             if r['deteccao']['sucesso'] and r['ocr']['match_exato'])
        
        metricas = {
            'dataset_tam': total,
            'deteccao': {
                'sucessos_deteccao': sucessos_deteccao,
                'deteccao_taxa': (sucessos_deteccao / total * 100) if total > 0 else 0.0,
                'media_iou': media_iou,
                'limiar_iou': self.limiar_iou
            },
            'ocr': {
                'matches_exatos': matches_exatos,
                'acuracia_ocr': acuracia_ocr,
                'media_acuracia_char': media_acuracia_char
            },
            'overall': {
                'sucesso_geral': sucesso_geral,
                'sucesso_taxa': (sucesso_geral / total * 100) if total > 0 else 0.0
            }
        }
        
        return metricas
    
    def imprimir_resumo(self):
        metricas = self.calcular_metricas_gerais()
        
        if not metricas:
            print("Nenhum resultado para calcular métricas.")
            return
        
        print(f"  MÉTRICAS DE AVALIAÇÃO")
        print(f"{'='*70}")
        print(f"Dataset: {metricas['dataset_tam']} imagens")
        print(f"\n[DETECÇÃO DE PLACAS]")
        print(f"  Taxa de Detecção: {metricas['deteccao']['deteccao_taxa']:.1f}%")
        print(f"  IoU Médio: {metricas['deteccao']['media_iou']:.3f}")
        print(f"  Detecções Bem-sucedidas (IoU ≥ {metricas['deteccao']['limiar_iou']}): {metricas['deteccao']['sucessos_deteccao']}")
        print(f"\n[OCR - RECONHECIMENTO]")
        print(f"  Acurácia (placas completas corretas): {metricas['ocr']['acuracia_ocr']:.1f}%")
        print(f"  Acurácia Média por Caractere: {metricas['ocr']['media_acuracia_char']:.1f}%")
        print(f"  Placas Reconhecidas Exatamente: {metricas['ocr']['matches_exatos']}")
        print(f"\n[DESEMPENHO GERAL]")
        print(f"  Taxa de Sucesso Geral: {metricas['overall']['sucesso_taxa']:.1f}%")
        print(f"  (Detectou corretamente E reconheceu o texto)")
        print(f"{'='*70}\n")
    
    def salvar_relatorio(self, caminho_saida):
        relatorio = {
            'metricas': self.calcular_metricas_gerais(),
            'relatorio_detalhado': self.resultados
        }
        
        with open(caminho_saida, 'w', encoding='utf-8') as f:
            json.dump(relatorio, f, indent=2, ensure_ascii=False)