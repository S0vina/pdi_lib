from typing import Tuple
import numpy as np
import math


class Avaliate:
    """
    Classe que contém métodos para cálculo de parâmetros matemáticos
    para comparação e avaliação de imagens filtradas.

    Métodos
    -------
    psnr(src_img, proc_img, img_shape)
        Retorna o parâmetro psnr entre uma imagem original (source)
        e uma processada (proc).
    """

    @classmethod
    def psnr(
        cls, src_img: np.ndarray, proc_img: np.ndarray, img_shape: Tuple[int, int]
    ):
        """
        Argumentos
        ----------
            src_img : np.ndarray
                A imagem original (a qual se busca alcançar pela
                filtragem)
            proc_img : np.ndarray
                A imagem resultante da ruidosa submetida aos filtros.
            img_shape : Tupla de inteiros
                Forma da imagem.

        Retornos
        --------
            psnr_val : float
                O score psrn calculado.
        """

        def mse(src_img: np.ndarray, p_img: np.ndarray, img_s: Tuple[int, int]):
            img_h, img_w = src_img
            weight = img_h * img_w
            sum = 0.0

            for i in range(img_h):
                for j in range(img_w):
                    sum += (src_img[i][j] - p_img[i][j]) ** 2

            mse = sum / weight

            return mse

        mse_val = mse(src_img, proc_img, img_shape)

        if mse_val == 0:
            return float("inf")

        max_val = np.iinfo(src_img.dtype).max

        psnr_val = 20 * math.log10(max_val / math.sqrt(mse_val))

        return psnr_val

    @classmethod
    def ssim(
        cls,
        src_img: np.ndarray,
        proc_img: np.ndarray,
        img_shape: Tuple[int, int],
        waste_map: bool = False,
        lum_exp: float = 1,
        cont_exp: float = 1,
        struct_exp: float = 1,
    ):
        pass
