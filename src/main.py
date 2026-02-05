import cv2
import numpy as np
import os
import json
from pre_processamento import pre_processamento_img as pre_processamento 
from deteccao import detectar
from metricas import RastreadorMetricas
from cores import VERDE, VERMELHO, RESET, AMARELO

def obter_nome_img(caminho_img):
    return caminho_img.split('/')[-1].split('.')[0]

def garantir_dirs_saida():
    dirs = [
        '../out/pre_processadas',
        '../out/placas',
        '../out/segmentacao',
        '../out/relatorios'
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def carregar_anotacoes(caminho_anotacoes='anotacoes.json'): # Carrega anotações do dataset (ground truth)
    try:
        with open(caminho_anotacoes, 'r', encoding='utf-8') as f:
            dados = json.load(f)
            
        # Converte para dicionário indexado por nome_arquivo
        anotacoes = {}
        for item in dados.get('anotacoes', []):
            nome_arquivo = item['nome_arq']
            caixa = item.get('bounding_box', {})
            anotacoes[nome_arquivo] = {
                'texto_placa': item.get('texto_placa', ''),
                'tipo_placa': item.get('tipo_placa', 'DESCONHECIDA'),
                'caixa': (caixa.get('x', 0), caixa.get('y', 0), 
                        caixa.get('w', 0), caixa.get('h', 0))
            }
        
        return anotacoes
        
    except FileNotFoundError:
        print(f" {VERMELHO}Arquivo {caminho_anotacoes} não encontrado.{RESET}")
        
        return {}
        
    except json.JSONDecodeError as e:
        print(f" {VERMELHO}Erro ao ler {caminho_anotacoes}: {e}{RESET}")
        return {}

def main():
    print(f"\n{'='*80}")
    print(f"  SISTEMA DE RECONHECIMENTO DE PLACAS")
    print(f"{'='*80}\n")
    
    garantir_dirs_saida()
    
    # Carrega dataset anotado (com bounding boxes)
    anotacoes = carregar_anotacoes('anotacoes.json')
    
    # Lista arquivos de imagem
    extensoes = ['.png', '.jpg', '.jpeg']
    arquivos_img = []
    
    for arquivo in os.listdir('../imagens'):
        caminho = os.path.join('../imagens', arquivo)
        if os.path.isfile(caminho) and os.path.splitext(caminho)[1].lower() in extensoes:
            arquivos_img.append((arquivo, caminho))
    
    print(f"Total de imagens no diretório: {len(arquivos_img)}")
    print(f"Imagens com anotações: {len(anotacoes)}")
    print(f"{'='*80}\n")
    
    # Inicializa rastreador de métricas
    rastreador_metricas = RastreadorMetricas()
    
    # Processa cada imagem
    for idx, (arquivo, caminho) in enumerate(arquivos_img, 1):
        print(f"{'─'*80}")
        print(f"[{idx}/{len(arquivos_img)}] Processando: {arquivo}")
        print(f"{'─'*80}")
        
        # Busca anotação (ground truth)
        gt = anotacoes.get(arquivo)
        
        if gt:
            print(f"Ground Truth:")
            print(f"  Placa: {gt['texto_placa']}")
            print(f"  Tipo: {gt['tipo_placa']}")
            print(f"  Caixa: {gt['caixa']}")
        else:
            print(f" {VERMELHO}Imagem sem anotação{RESET}")
        
        print()
        
        try:
            # Lê imagem
            img = cv2.imread(caminho)
            
            if img is None:
                print(f" {VERMELHO}Erro ao ler a imagem{RESET}\n")
                if gt:
                    rastreador_metricas.add_resultado(arquivo, None, gt['caixa'], "", gt['texto_placa'])
                continue
            
            # Pré-processamento
            img_pre_processada = pre_processamento(img)
            nome_saida = f"pre_processada_{obter_nome_img(caminho)}.jpg"
            cv2.imwrite(f"../out/pre_processadas/{nome_saida}", img_pre_processada)
            
            # Detecção, Classificação, Segmentação e OCR
            resultado = detectar(img_pre_processada, img, obter_nome_img(caminho), mostrar_passos=False)
            
            print(f"\nResultado:")
            print(f"  Texto reconhecido: '{resultado['texto']}'")
            print(f"  Tipo detectado: {resultado['tipo_placa']}")
            print(f"  Caracteres segmentados: {resultado['num_chars']}")
            print(f"  Caixa detectada: {resultado['caixa']}")
            
            # Calcula métricas (se houver ground truth)
            if gt:
                # Chamada para adicionar resultado (calcula IoU e match exato)
                resultado_metricas_detalhado = rastreador_metricas.add_resultado(
                    nome_img=arquivo,
                    caixa_detectada=resultado['caixa'],
                    caixa_gt=gt['caixa'],
                    texto_reconhecido=resultado['texto'],
                    texto_esperado=gt['texto_placa'],
                    tipo_placa=resultado['tipo_placa']
                )
                
                # Mostra comparação
                print(f"\n  Comparação:")
                print(f"    Esperado:     '{gt['texto_placa']}'")
                print(f"    Reconhecido:  '{resultado['texto']}'")
                
                match_exato = resultado_metricas_detalhado['ocr']['match_exato']
                sucesso_deteccao = resultado_metricas_detalhado['deteccao']['sucesso']
                
                if match_exato and sucesso_deteccao:
                    print(f"    Status: {VERDE}CORRETO{RESET}")
                elif match_exato and not sucesso_deteccao:
                    print(f"    Status: {VERDE}CORRETO{RESET}{AMARELO} (IoU INCORRETO){RESET}")
                else:
                    print(f"    Status: {VERMELHO}INCORRETO{RESET}")
            
        except Exception as e:
            print(f" {VERMELHO}Erro ao processar:{RESET} {str(e)}")
            import traceback
            traceback.print_exc()
            
            if gt:
                rastreador_metricas.add_resultado(arquivo, None, gt['caixa'], "", gt['texto_placa'])
        
        print()
    
    # Mostra resumo das métricas
    if anotacoes:
        print(f"\n{'='*80}")
        rastreador_metricas.imprimir_resumo()
        
        # Salva relatórios
        rastreador_metricas.salvar_relatorio('../out/relatorios/relatorio_metricas.json')
        
        # Salva relatório detalhado
        salvar_relatorio(rastreador_metricas, '../out/relatorios/relatorio_detalhado.txt')
    else:
        print(f"\n {VERMELHO}Nenhuma anotação encontrada.{RESET}")

def salvar_relatorio(rastreador_metricas, caminho_saida):
    metricas = rastreador_metricas.calcular_metricas_gerais()
    
    with open(caminho_saida, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("  RELATÓRIO DETALHADO - SISTEMA DE RECONHECIMENTO DE PLACAS\n")
        f.write("="*80 + "\n\n")
        
        # Métricas gerais
        f.write("MÉTRICAS GERAIS\n")
        f.write("-"*80 + "\n")
        f.write(f"Dataset: {metricas['dataset_tam']} imagens\n\n")
        
        f.write("DETECÇÃO:\n")
        f.write(f"  Taxa de Detecção: {metricas['deteccao']['deteccao_taxa']:.1f}%\n")
        f.write(f"  IoU Médio: {metricas['deteccao']['media_iou']:.3f}\n")
        f.write(f"  Threshold IoU: {metricas['deteccao']['limiar_iou']}\n\n")
        
        f.write("OCR:\n")
        f.write(f"  Acurácia (placas completas): {metricas['ocr']['acuracia_ocr']:.1f}%\n")
        f.write(f"  Acurácia por caractere: {metricas['ocr']['media_acuracia_char']:.1f}%\n\n")
        
        f.write("GERAL:\n")
        f.write(f"  Taxa de Sucesso: {metricas['overall']['sucesso_taxa']:.1f}%\n")
        f.write("="*80 + "\n\n")
        
        # Resultados individuais
        f.write("RESULTADOS INDIVIDUAIS\n")
        f.write("-"*80 + "\n\n")
        
        for resultado in rastreador_metricas.resultados:
            f.write(f"Imagem: {resultado['imagem']}\n")
            f.write(f"  Esperado: {resultado['ocr']['esperado']}\n")
            f.write(f"  Reconhecido: {resultado['ocr']['reconhecido']}\n")
            f.write(f"  IoU: {resultado['deteccao']['iou']:.3f}\n")
            f.write(f"  Acurácia caracteres: {resultado['ocr']['char_acuracia']:.1f}%\n")
            f.write(f"  Match exato: {'SIM' if resultado['ocr']['match_exato'] else 'NAO'}\n")
            f.write(f"  Tipo: {resultado['tipo_placa']}\n")
            f.write("\n")

if __name__ == "__main__":
    main()