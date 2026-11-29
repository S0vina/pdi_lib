from pdi.src.core.mask import Mask
from typing import Tuple
import numpy as np


class NonLinearSpatialFilter:
    """
    Classe que contém métodos para aplicação de filtros espaciais
    não lineares.

    Métodos
    -------
    median(img, img_shape, n)
        Aplica um filtro de mediana sobre a imagem, o qual seleciona
        o nível de intensidade central da região de interesse.
    max_filter(img, img_shape, n)
        Aplica um filtro de máxima, o qual seleciona o maior valor
        entre os níveis de intensidade para cada região de interesse
        onde a mascara encaixa.
    min_filter(img, img_shape, n)
        Aplica um filtro de mínimo, o qual seleciona o menor valor
        entre os níveis de intensidade para cada região de interesse
        onde a mascara encaixa.
    adaptive_denoise(img, img_shape, n, noise_variance)
        Aplica um filtro de média adaptativo sobre a imagem passada.
    adaptive_median(img, img_shape, n, max_mask)
        Aplica um filtro de mediana adaptativo sobre a imagem passada.
    """

    @classmethod
    def median(
        cls, img: np.ndarray, img_shape: Tuple[int, int], n: int = 3
    ) -> np.ndarray:
        """
        Aplica um filtro de mediana sobre a imagem, ideal para
        tratamento de ruído sal & pimenta.

        Argumentos
        ----------
        img : np.ndarray
            Imagem a ser filtrada.
        img_shape : Tuple[int, int]
            Dimensões da imagem no formato ``(altura, largura)``
        n : int
            Ordem da matriz quadrada que representará o Kernel
            aplicado sobre a imagem. Padrão: 3.

        Retornos
        --------
        np.ndarray
            Matriz com os valores filtrados após aplicação do filtro
            de mediana.

        Excecoes
        --------
        ValueError
            Para filtros clássicos, é padrão o uso de kernels
            quadrados de ordem impar.
        """

        if n % 2 != 1:
            raise ValueError(
                "A mascara aplicada na imagem (n) deve ser de ordem impar."
            )
        img_h, img_w = img_shape
        matriz = np.zeros((img_h, img_w), dtype=np.uint8)
        mask = Mask.any_shape(None, None, n, n, 0)
        center = (n * n) // 2

        for i in range(img_h):
            for j in range(img_w):
                if mask.it_fits(i, j, img_shape):
                    roi = mask.get_list(i, j, img)
                    roi.sort()
                    matriz[i][j] = roi[center]

        return matriz

    @classmethod
    def max_filter(
        cls, img: np.ndarray, img_shape: Tuple[int, int], n: int = 3
    ) -> np.ndarray:
        """
        Aplica um filtro de máxima sobre a imagem, o qual seleciona
        os maiores valores entre os vizinhos do pixel central
        a cada iteração.

        Argumentos
        ----------
        img : np.ndarray
            Imagem a ser filtrada.
        img_shape : Tuple[int, int]
            Dimensões da imagem no formato ``(altura, largura)``
        n : int
            Ordem da matriz quadrada que representará o Kernel
            aplicado sobre a imagem. Padrão: 3.

        Retornos:
        ---------
        np.ndarray
            Matriz com os valores filtrados após aplicação do filtro
            de máxima.

        Excecoes
        --------
        ValueError
            Para filtros clássicos, é padrão o uso de kernels
            quadrados de ordem impar.
        """

        if n % 2 != 1:
            raise ValueError(
                "A mascara aplicada na imagem (n) deve ser de ordem impar."
            )

        img_h, img_w = img_shape
        matriz = np.zeros((img_h, img_w), dtype=np.uint8)
        mask = Mask.any_shape(None, None, n, n, 1)
        pointer_value = (n * n) - 1

        for i in range(img_h):
            for j in range(img_w):
                if mask.it_fits(i, j, img_shape):
                    roi = mask.get_list(i, j, img)
                    roi.sort()
                    matriz[i][j] = roi[pointer_value]

        return matriz

    @classmethod
    def min_filter(
        cls, img: np.ndarray, img_shape: Tuple[int, int], n: int = 3
    ) -> np.ndarray:
        """
        Aplica um filtro de mínimo sobre a imagem, o qual seleciona
        os menores valores entre os vizinhos do pixel central
        a cada iteração.

        Argumentos
        ----------
        img : np.ndarray
            Imagem a ser filtrada.
        img_shape : Tuple[int, int]
            Dimensões da imagem no formato ``(altura, largura)``
        n : int
            Ordem da matriz quadrada que representará o Kernel
            aplicado sobre a imagem. Padrão: 3.

        Retornos:
        ---------
            np.ndarray
            Matriz com os valores filtrados após aplicação do filtro
            de mínimo.

        Excecoes
        --------
        ValueError
            Para filtros clássicos, é padrão o uso de kernels
            quadrados de ordem impar.
        """

        if n % 2 != 1:
            raise ValueError(
                "A mascara aplicada na imagem (n) deve ser de ordem impar."
            )

        img_h, img_w = img_shape
        matriz = np.zeros((img_h, img_w), dtype=np.uint8)
        mask = Mask.any_shape(None, None, n, n, 1)
        pointer_value = 0

        for i in range(img_h):
            for j in range(img_w):
                if mask.it_fits(i, j, img_shape):
                    roi = mask.get_list(i, j, img)
                    roi.sort()
                    matriz[i][j] = roi[pointer_value]

        return matriz

    @classmethod
    def adaptive_denoise(
        cls,
        img: np.ndarray,
        img_shape: Tuple[int, int],
        n: int,
        noise_variance: float,
    ) -> np.ndarray:
        """
        Aplica um filtro adaptativo de média.

        Argumentos
        ----------
        img : np.ndarray
            Imagem a ser filtrada.
        img_shape : Tuple[int, int]
            Dimensões da imagem no formato ``(altura, largura)``
        n : int
            Ordem da matriz quadrada que representará o Kernel
            aplicado sobre a imagem.
        noise_variance : float
            Variância do ruído que deve ser adqurida por meio de
            análise prévia da imagem.

        Retornos
        --------
        np.ndarray
            Matriz com os valores filtrados após aplicação do filtro
            adaptativo de média.

        Excecoes
        --------
        ValueError
            Para filtros clássicos, é padrão o uso de kernels
            quadrados de ordem impar.
        """

        if n % 2 == 0:
            raise ValueError(
                "A mascara aplicada na imagem (n) deve ser de ordem impar."
            )
        if noise_variance == 0.0:
            return img

        img_h, img_w = img_shape
        f_matrix = img.copy()
        sq_matrix = img.astype(np.float64) ** 2
        lp_mask = Mask.from_type(Mask.LOW_PASS, Mask.EIGHT_NEIGHBOR, n)

        for i in range(img_h):
            for j in range(img_w):
                if lp_mask.it_fits(i, j, img_shape):
                    local_avg = lp_mask.dot_product(
                        i, j, img, img_shape, float_type=True
                    )

                    local_variance = lp_mask.get_local_variance(
                        i, j, sq_matrix, img_shape, local_avg
                    )

                    if local_variance == 0:
                        p_intensity = local_avg

                    else:
                        p_intensity = img[i][j] - (
                            (noise_variance / local_variance) * (img[i][j] - local_avg)
                        )
                        f_matrix[i][j] = int(p_intensity)

        return f_matrix

    @classmethod
    def adaptive_median(
        cls,
        img: np.ndarray,
        img_shape: Tuple[int, int],
        n: int = 3,
        max_mask: int = 11,
    ) -> np.ndarray:
        """
        Aplica um filtro adaptativo de mediana sobre a imagem.

        Argumentos
        ----------
        img : np.ndarray
            Imagem a ser filtrada.
        img_shape : Tuple[int, int]
            Dimensões da imagem no formato ``(altura, largura)``
        n : int
            Ordem da matriz quadrada que representará o Kernel
            aplicado sobre a imagem. Padrão: 3.
        max_mask : int
            Valor máximo o qual a mascara pode ser expandida para
            definição do valor de inteisdade adequado. Quanto maior
            a densidade do ruído, maior deve ser o tamanho máximo.
            Padrão: 11.

        Retornos
        --------
        np.ndarray
            Matriz com os valores filtrados após aplicação do filtro
            adaptativo de mediana.

        Excecoes
        --------
        ValueError
            Para filtros clássicos, é padrão o uso de kernels
            quadrados de ordem impar.
        """

        if n % 2 == 0:
            raise ValueError(
                "A mascara aplicada na imagem (n) deve ser de ordem impar."
            )

        img_h, img_w = img_shape
        result_img = np.zeros((img_h, img_w))

        for i in range(img_h):
            for j in range(img_w):
                current_n = n
                pixel_processed = False

                while not pixel_processed and current_n < max_mask:
                    mask = Mask.any_shape(
                        None, Mask.EIGHT_NEIGHBOR, current_n, current_n, 1
                    )
                    if not mask.it_fits(i, j, img_shape):
                        result_img[i][j] = img[i][j]
                        break

                    flat_roi = mask.get_list(i, j, img)
                    flat_roi.sort()

                    # --- STAGE A ---
                    z_min = flat_roi[0]
                    z_med = flat_roi[len(flat_roi) // 2]
                    z_max = flat_roi[-1]

                    # verifica se não é ruido
                    if z_min < z_med < z_max:
                        # --- STAGE B ---
                        z_xy = img[i][j]

                        if z_min < z_xy < z_max:
                            result_img[i][j] = z_xy

                        else:
                            result_img[i][j] = z_med

                        pixel_processed = True

                    else:
                        current_n += 2

                if not pixel_processed:
                    result_img[i][j] = z_med

        return result_img
