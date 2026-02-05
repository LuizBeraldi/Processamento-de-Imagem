import cv2
import json
import os
import sys

class FerramentaAnotacao:
    def __init__(self):
        self.anotacoes = []
        self.img_atual = None
        self.nome_arquivo_atual = None
        self.caixa = []
        self.desenhando = False
        self.img_temporaria = None
        
    def callback_mouse(self, evento, x, y, flags, param): # Callback para eventos do mouse    
        if evento == cv2.EVENT_LBUTTONDOWN:
            self.desenhando = True
            self.caixa = [x, y]
            
        elif evento == cv2.EVENT_MOUSEMOVE:
            if self.desenhando:
                self.img_temporaria = self.img_atual.copy()
                cv2.rectangle(self.img_temporaria, 
                            (self.caixa[0], self.caixa[1]), 
                            (x, y), 
                            (0, 255, 0), 2)
                cv2.imshow('Ferramenta de Anotacao', self.img_temporaria)
                
        elif evento == cv2.EVENT_LBUTTONUP:
            self.desenhando = False
            self.caixa.extend([x, y])
            cv2.rectangle(self.img_atual, 
                        (self.caixa[0], self.caixa[1]), 
                        (self.caixa[2], self.caixa[3]), 
                        (0, 255, 0), 2)
            cv2.imshow('Ferramenta de Anotacao', self.img_atual)
    
    def anotar_img(self, caminho_img): # Anota uma única imagem
        self.nome_arquivo_atual = os.path.basename(caminho_img)
        self.img_atual = cv2.imread(caminho_img)
        
        if self.img_atual is None:
            print(f"Erro ao ler: {caminho_img}")
            return None
        
        # Redimensiona se muito grande
        altura, largura = self.img_atual.shape[:2]
        dim_max = 1000
        if max(altura, largura) > dim_max:
            escala = dim_max / max(altura, largura)
            nova_largura = int(largura * escala)
            nova_altura = int(altura * escala)
            self.img_atual = cv2.resize(self.img_atual, (nova_largura, nova_altura))
            print(f"Imagem redimensionada para: {nova_largura}x{nova_altura}")
        
        self.caixa = []
        
        cv2.namedWindow('Ferramenta de Anotacao')
        cv2.setMouseCallback('Ferramenta de Anotacao', self.callback_mouse)
        
        print(f"\n{'='*70}")
        print(f"Anotando: {self.nome_arquivo_atual}")
        print(f"{'='*70}")
        print("Instruções:")
        print("  - Arraste o mouse para desenhar a bounding box da placa")
        print("  - 'S' para salvar a anotação")
        print("  - 'R' para recomeçar")
        print("  - 'Q' para pular esta imagem")
        print("  - ESC para sair")
        
        while True:
            cv2.imshow('Ferramenta de Anotacao', self.img_atual)
            chave = cv2.waitKey(1) & 0xFF
            
            if chave == ord('s'):  # Salvar
                if len(self.caixa) == 4:
                    # Converte para formato (x, y, w, h)
                    x = min(self.caixa[0], self.caixa[2])
                    y = min(self.caixa[1], self.caixa[3])
                    w = abs(self.caixa[2] - self.caixa[0])
                    h = abs(self.caixa[3] - self.caixa[1])
                    
                    # Solicita informações da placa
                    print(f"\nBounding box selecionada: ({x}, {y}, {w}, {h})")
                    
                    texto_placa = input("Digite o texto da placa (ex: ABC1234): ").strip().upper()
                    tipo_placa = input("Tipo da placa (ANTIGA/MERCOSUL): ").strip().upper()
                    
                    anotacao = {
                        'nome_arq': self.nome_arquivo_atual,
                        'texto_placa': texto_placa,
                        'tipo_placa': tipo_placa,
                        'bounding_box': {
                            'x': int(x),
                            'y': int(y),
                            'w': int(w),
                            'h': int(h)
                        }
                    }
                    
                    cv2.destroyAllWindows()
                    return anotacao
                else:
                    print("Desenhe a bounding box primeiro")
                    
            elif chave == ord('r'):  # Recomeçar
                self.img_atual = cv2.imread(caminho_img)
                if max(altura, largura) > dim_max:
                    self.img_atual = cv2.resize(self.img_atual, (nova_largura, nova_altura))
                self.caixa = []
                
            elif chave == ord('q'):  # Pular
                cv2.destroyAllWindows()
                return None
                
            elif chave == 27:  # ESC - Sair completamente
                cv2.destroyAllWindows()
                return 'EXIT'
        
        cv2.destroyAllWindows()
        return None
    
    def processar_diretorio(self, dir_img='../imagens', arquivo_saida='anotacoes.json'): # Processa todas as imagens de um diretório
        # Carrega anotações existentes se houver
        if os.path.exists(arquivo_saida):
            try:
                with open(arquivo_saida, 'r', encoding='utf-8') as f:
                    dados = json.load(f)
                    self.anotacoes = dados.get('anotacoes', [])
                print(f" Carregadas {len(self.anotacoes)} anotações existentes")
            except:
                print(" Erro ao carregar anotações existentes.")
        
        # Cria lista de arquivos já anotados
        arquivos_anotados = {ann['nome_arq'] for ann in self.anotacoes}
        
        # Lista imagens
        extensoes = ['.png', '.jpg', '.jpeg']
        arquivos_img = []
        
        for arquivo in os.listdir(dir_img):
            caminho = os.path.join(dir_img, arquivo)
            if os.path.isfile(caminho) and os.path.splitext(caminho)[1].lower() in extensoes:
                if arquivo not in arquivos_anotados:
                    arquivos_img.append((arquivo, caminho))
        
        print(f"\n{'='*70}")
        print(f"  FERRAMENTA DE ANOTAÇÃO DE PLACAS")
        print(f"{'='*70}")
        print(f"Imagens para anotar: {len(arquivos_img)}")
        print(f"Já anotadas: {len(arquivos_anotados)}")
        print(f"{'='*70}\n")
        
        if not arquivos_img:
            print(" Todas as imagens já foram anotadas")
            return
        
        # Processa cada imagem
        for idx, (arquivo, caminho) in enumerate(arquivos_img, 1):
            print(f"\n[{idx}/{len(arquivos_img)}]")
            
            resultado = self.anotar_img(caminho)
            
            if resultado == 'EXIT':
                break
            elif resultado is not None:
                self.anotacoes.append(resultado)
                print(f" Anotação salva para {arquivo}")
                
                # Salva após cada anotação (backup incremental)
                self.salvar_anotacoes(arquivo_saida)
            else:
                print(f" Pulada: {arquivo}")
        
        # Salva versão final
        self.salvar_anotacoes(arquivo_saida)
        
        print(f"\n{'='*70}")
        print(f"  CONCLUÍDO")
        print(f"{'='*70}")
        print(f"Total de anotações: {len(self.anotacoes)}")
        print(f"Arquivo salvo em: {arquivo_saida}")
        print(f"{'='*70}\n")
    
    def salvar_anotacoes(self, arquivo_saida): # Salva anotações em arquivo JSON
        dados = {
            "anotacoes": self.anotacoes
        }
        
        with open(arquivo_saida, 'w', encoding='utf-8') as f:
            json.dump(dados, f, indent=2, ensure_ascii=False)

def main():
    ferramenta = FerramentaAnotacao()
    
    # Verifica diretório de imagens
    dir_img = '../imagens'
    if not os.path.exists(dir_img):
        print(f" Diretório não encontrado: {dir_img}")
        return
    
    # Inicia anotação
    ferramenta.processar_diretorio(dir_img=dir_img, arquivo_saida='anotacoes.json')

if __name__ == "__main__":
    main()