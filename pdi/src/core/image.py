from pathlib import Path
from typing import Union
from matplotlib import cm
import numpy as np
import matplotlib.pyplot as plt
import cv2


class Image:
    """
    A class to abstract possible Image wanted manipulations

    Methods
    -------
    get_data(path)
        Put in the setted variable a matrix that represents the
        image in the given Path

    save(img, path)
        By receiving the wanted matrix image you want to save and the
        Path it should be store, saves the img.

    plot(img)
        By receiving the wanted matrix image you want to plot,
        Display in the monitor after be called


    compare(img_one, img_two)
        By receiving the two wanted matrix image you want to compare,
        it shows both side to side for visual analysis
    """

    @classmethod
    def get_data(cls, path: Union[str, Path]) -> np.ndarray:
        try:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            arr = np.asarray(img)

            return arr

        except Exception as e:
            raise IOError(f"The image opened on {path} has an issue: {e}")

    @classmethod
    def save(cls, img: np.ndarray, path: Union[str, Path]) -> None:
        cv2.imwrite(path, img)

        # TODO: Colocar verificação de extensão que a imagem está sendo salva.
        # Exemplo: Vai ser em .jpeg? .png? .bmp? .raw?

    @classmethod
    def plot(cls, img: np.ndarray):
        plt.imshow(img, cmap="gray")
        plt.show()

    @classmethod
    def compare(cls, img_one: np.ndarray, img_two: np.ndarray):
        fig, ax = plt.subplot_mosaic([["img_one", "img_two"]], figsize=(7, 3.5))

        ax["img_one"].imshow(img_one, cmap="gray")
        ax["img_one"].set_title("img_one")
        ax["img_one"].axis("off")

        ax["img_two"].imshow(img_two, cmap="gray")
        ax["img_two"].set_title("img_two")
        ax["img_two"].axis("off")

        plt.show()

        # TODO Colocar flags para possibilitar dois tipos de comparação:
        # Apenas visual e com dados matemáticos (PSNR e SSIM).
