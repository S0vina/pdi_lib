from pdi.src.core.mask import Mask
from typing import Tuple
import numpy as np


class LinearSpatialFilter:
    """
    Classe com métodos que implementam operações espaciais adaptadas
    diretamente do Livro do Gonzales.

    Métodos
    -------
    correlation(img_matrix, img_shape, mask)
        Realiza a operação de correlação, deslizando a mascara sobre
        a matriz da imagem e realizando o produto escalar.
    convolution(img_matrix, img_shape, mask)
        Realiza a operação de convolução, rotacionando a mascara
        passada e deslizando-a sobre a imagem, realizando o
        produto escalar onde ela "encaixa"
    low_pass(img_matrix, img_shape)
        Aplica o filtro de passa-baixa sobre a imagem passada como
        parâmetro.
    laplassian(img_matrix, img_shape, neighboor)
        Aplica o filtro laplaciano sobre a imagem passada como
        parâmetro.
    """

    # transformar em @staticmethod? O usuário realmente precisa
    # ter acesso a esse metódo?
    @classmethod
    def correlation(
        cls, img_matrix: np.ndarray, img_shape: Tuple[int, int], mask: Mask
    ) -> np.ndarray:
        """
        Operação de correlação sobre a imagem, realizando
        o produto escalar da mascara com a região de interesse,
        sempre que a mascara "encaixa".

        Parâmetros
        ----------
        img_matrix : np.ndarray
            Matriz dos níveis de intensidade de cada pixel da imagem.
        img_shape : Tuple[int, int]
            Dimensões da imagem no formato ``(altura, largura)``.
        mask : Mask
            Mascara aplicada na correlação.

        Retornos
        --------
        int_matrix : np.ndarray
            A matriz obtida a partir da correlação da mascara e
            da imagem original.
        """
        img_h, img_w = img_shape
        mask_h, mask_w = mask.shape

        result_matrix = np.zeros_like(img_matrix)

        for i in range(img_h):
            for j in range(img_w):
                if mask.it_fits(i, j, img_shape):
                    roi = img_matrix[i : i + mask_h, j : j + mask_w]

                    result_matrix[i][j] = round(
                        min(255, max(0, np.sum(roi * mask.array)))
                    )

        int_matrix = np.clip(result_matrix, 0, 255).astype(np.uint8)
        return int_matrix

    # transformar em @staticmethod? O usuário realmente precisa
    # ter acesso a esse metódo?
    @classmethod
    def convolution(
        cls, img_matrix: np.ndarray, img_shape: Tuple[int, int], mask: Mask
    ) -> np.ndarray:
        """
        Operação de convulação sobre a imagem, realizando
        o produto escalar da mascara invertida com a região de interesse,
        sempre que a mascara "encaixa".

        Parâmetros
        ----------
        img_matrix : np.ndarray
            Matriz dos níveis de intensidade de cada pixel da imagem.
        img_shape : Tuple[int, int]
            Dimensões da imagem no formato ``(altura, largura)``.
        mask : Mask
            Mascara aplicada na correlação (invertida no método).

        Retornos
        --------
        int_matrix : np.ndarray
            A matriz obtida a partir da correlação da mascara e
            da imagem original.
        """

        img_h, img_w = img_shape

        # inversão da mascara para convolução
        flipped_mask = Mask.flip(mask)
        f_mask_h, f_mask_w = flipped_mask.shape

        result_matrix = np.zeros((img_h, img_w))

        for i in range(img_h):
            for j in range(img_w):
                result_matrix[i][j] = flipped_mask.dot_product(
                    i, j, img_matrix, img_shape
                )
        int_matrix = np.clip(result_matrix, 0, 255).astype(np.uint8)

        return int_matrix

    @classmethod
    def low_pass(cls, img_matrix: np.ndarray, img_shape: Tuple[int, int]):
        """
        "Filtragem" de passa-baixa utilizando convolução.

        Parâmetros
        ----------
        img_matrix : np.ndarray
            Matriz dos níveis de intensidade de cada pixel da imagem.
        img_shape : Tuple[int, int]
            Dimensões da imagem no formato ``(altura, largura)``.

        Retornos
        --------
        low_pass_matrix : np.ndarray
            Matriz dos níveis de intensidade da imagem original
            modificada pelo filtro de passa-baixa.
        """

        mask = Mask.from_type(Mask.LOW_PASS, Mask.EIGHT_NEIGHBOR)

        return cls.convolution(img_matrix, img_shape, mask)

    @classmethod
    def laplassian(
        cls,
        img_matrix: np.ndarray,
        img_shape: Tuple[int, int],
        neighboor: str = Mask.EIGHT_NEIGHBOR,
    ) -> np.ndarray:
        """
        Filtro Laplaciano utilizando convolução.

        Argumentos
        ----------
        img_matrix : np.ndarray
            Matriz dos níveis de intensidade de cada pixel da imagem.
        img_shape : Tuple[int, int]
            Dimensões da imagem no formato ``(altura, largura)``.
        neighboor : str
            Tipo de vizinhança considerada na aplicação do filtro
            (padrão = vizinhança-8).

        Retornos
        --------
        np.ndarray
            Matriz dos níveis de intensidade da imagem original
            modificada pelo filtro Laplaciano.

        Excecoes
        --------
        ValueError
            Se o modo de vizinhança informado não for suportado ou as
            dimensões forem incompatíveis.
        """

        if neighboor is not Mask.EIGHT_NEIGHBOR or Mask.FOUR_NEIGHBOR:
            raise ValueError

        mask = Mask.from_type(Mask.LAPLASSIAN, neighboor)
        img_h, img_w = img_shape

        instance = np.zeros_like(img_matrix)

        for i in range(img_h):
            for j in range(img_w):
                val = float(img_matrix[i][j]) + float(
                    mask.dot_product(i, j, img_matrix, img_shape)
                )
                instance[i][j] = int(min(255, max(0, val)))

        return instance
