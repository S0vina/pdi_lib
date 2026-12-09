from pathlib import Path
from typing import Union
import numpy as np
import matplotlib.pyplot as plt
import cv2


class Image:
    """
    Classe para abstrair possíveis manipulações desejadas em imagens.

    Métodos
    -------
    get_data(path)
        Retorna uma matriz que representa a
        imagem no caminho (path) informado.

    save(img, path)
        Salva a imagem a partir do caminho (path) passado
        como argumento, salvando a imagem em disco.

    plot(img)
        Recebe a matriz da imagem a ser exibida e a mostra no monitor
        quando o método é chamado.

    compare(img_one, img_two)
        Recebe as duas matrizes de imagem a serem comparadas e exibe
        ambas lado a lado para análise visual.
    """

    @classmethod
    def get_data(cls, path: Union[str, Path]) -> np.ndarray:
        """
        Método que, a partir de um caminho (path), carrega a matriz
        da imagem em uma variável.

        Argumentos:
            path: str ou Path
                Aponta para a imagem de interesse.

        Retorna:
            np.ndarray: matriz com os níveis de intensidade da imagem
            em escala de cinza.
        """

        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise IOError(f"Arquivo não encontrado: {p}")

        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"cv2.imread não conseguiu ler a imagem: {p}")

        return np.asarray(img)

    @classmethod
    def crop_to_max(cls, img: np.ndarray, max_size: int = 64) -> np.ndarray:
        """
        Redimensiona a imagem para que nenhum lado ultrapasse max_size pixels.
        Mantém proporção. Sem interpolação — usa INTER_AREA para downsample.
        Retorna a imagem inalterada se já for pequena o suficiente.
        """
        h, w = img.shape[:2]
        if h <= max_size and w <= max_size:
            return img
        scale = max_size / max(h, w)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    @classmethod
    def save(cls, img: np.ndarray, path: Union[str, Path]) -> None:
        """
        Salva uma imagem da matriz passada em disco.

        Argumentos:
            img: np.ndarray
                Um np.ndarray que contém os níveis de intensidade
                de cada pixel da imagem.

            path: str ou Path
                String ou objeto path que aponta para o local
                onde a imagem deve ser salva

        Retorna:
            Nada
        """

        try:
            cv2.imwrite(path, img)
        except Exception as e:
            raise IOError(f"Diretório inexistente ou caminho incorreto {e}")

        # TODO: Colocar verificação de extensão que a imagem está sendo salva.
        # Exemplo: Vai ser em .jpeg? .png? .bmp? .raw?

    @classmethod
    def plot(cls, img: np.ndarray):
        """
        Exibe uma imagem por um pop-up quando chamado.

        Argumentos:
            img: np.ndarray
                A matriz que contém os níveis de intensidade
                da imagem

        Retorna:
            nada
        """
        try:
            plt.imshow(img, cmap="gray")
            plt.show()
        except Exception as e:
            raise IOError(f"Não foi possível exibir a imagem {e}")

    @classmethod
    def compare(cls, img_one: np.ndarray, img_two: np.ndarray):
        """
        Exibe duas imagens em um mosaico para permitir comparação
        visual.

        Argumentos:
            img_one: np.ndarray
                matriz que contém os níveis de intensidade da
                primeira imagem.

            img_two: np.ndarray
                matriz que contém os níveis de intensidade da
                segunda imagem.

        Retorna:
            nada
        """

        # Criação dos objetos referente a matplotlib para manipulação
        # da plotagem.
        try:
            fig, ax = plt.subplot_mosaic([["img_one", "img_two"]], figsize=(7, 3.5))
        except Exception as e:
            raise ImportError(
                f"Verifique se as dependências estão corretamente instaladas {e}"
            )

        ax["img_one"].imshow(img_one, cmap="gray")
        ax["img_one"].set_title("img_one")
        ax["img_one"].axis("off")

        ax["img_two"].imshow(img_two, cmap="gray")
        ax["img_two"].set_title("img_two")
        ax["img_two"].axis("off")

        try:
            plt.show()
        except Exception as e:
            raise IOError(
                f"Não foi possível exibir o mosaico. Verifique se as imagens são válidas {e}"
            )

        # TODO Colocar flags para possibilitar dois tipos de comparação:
        # Apenas visual e com dados matemáticos (PSNR e SSIM).
