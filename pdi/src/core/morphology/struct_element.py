from pdi.src.core.mask import Mask
from typing import Self, Tuple, List
import numpy as np
import cv2


class StructElement(Mask):
    # Variaveis globais vão ser definidas dessa forma
    CROSS = "cross"
    SQUARE = "square"
    ELIPSE = "elipse"

    def __init__(self, array, mt, mn, h: int, w: int) -> None:
        super().__init__(array, mt, mn, h, w)

    @classmethod
    def any_shape(
        cls,
        mask_type,
        mask_neighboor=None,
        height: int = 1,
        width: int = 1,
        weight: float | bool = True,
    ) -> Self:

        if height < 0 or width < 0:
            raise ValueError("height and width values should be greater than 0")

        array = np.full((height, width), weight, dtype=bool)
        return cls(array, mask_type, mask_neighboor, height, width)

    @classmethod
    def generate_kernel_sequence(cls, max_n: int, mask_type) -> List[Self]:
        return [cls.from_type(mask_type, n) for n in range(1, max_n + 1, 2)]

    @classmethod
    def thinning_sequence(cls) -> List[tuple]:
        base1 = np.array([[ 0,  0,  0],
                          [-1,  1, -1],
                          [ 1,  1,  1]], dtype=np.int8)

        base2 = np.array([[-1,  0,  0],
                          [ 1,  1,  0],
                          [ 1,  1, -1]], dtype=np.int8)

        sequence = []
        for k in range(4):
            for base in[base1, base2]:
                rotated = np.rot90(base, k=-k)  # horário
                sequence.append((rotated))

        return sequence

    @classmethod
    def convexhull_sequence(cls) -> List[tuple]:
        base = np.array([[ 1, -1, -1],
                         [ 1,  0, -1],
                         [ 1, -1, -1]], dtype=np.int8)

        sequence = []
        for k in range(4):
            rotated = np.rot90(base, k=-k)
            sequence.append(rotated)

        return sequence

    @classmethod
    def pruning_sequence(cls):
        b1 = np.array([[-1,  0,  0],
                       [ 1,  1,  0],
                       [-1,  0,  0]], dtype=np.int8)

        b2 = np.array([[ 1,  0,  0],
                       [ 0,  1,  0],
                       [ 0,  0,  0]], dtype=np.int8)

        sequence = []
        for k in range(4):
            for base in[b1, b2]:
                rotated = np.rot90(base, k=-k)
                sequence.append(rotated)

        return sequence

    @classmethod
    def from_type(cls, mask_type, n: int = 3):
        if n % 2 != 1:
            raise ValueError("a pair mask is not implemented in this lib")

        cv2_map = {
            cls.CROSS:  cv2.MORPH_CROSS,
            cls.SQUARE: cv2.MORPH_RECT,
            cls.ELIPSE: cv2.MORPH_ELLIPSE,
        }

        if mask_type not in cv2_map:
            raise ValueError(f"Unknown mask type: {mask_type}")

        array = cv2.getStructuringElement(cv2_map[mask_type], (n, n)).astype(bool)
        return cls(array, mask_type, None, n, n)
        
    # Kernel mapping for Dilatation operation
    def _hits(
        self, center_i, center_j, img_matrix: np.ndarray, img_shape: Tuple[int, int]
    ) -> bool:
        img_h, img_w = img_shape
        mask_h, mask_w = self.shape  # ou self.height, self.width

        h_half = mask_h // 2
        w_half = mask_w // 2

        for i in range(mask_h):
            for j in range(mask_w):
                mask_val = self.array[i][j]

                if not mask_val:
                    continue

                img_r = center_i + (i - h_half)
                img_c = center_j + (j - w_half)

                # regiões fora de borda como 0
                if img_r < 0 or img_r >= img_h or img_c < 0 or img_c >= img_w:
                    pixel_val = 0
                else:
                    pixel_val = img_matrix[img_r][img_c]

                if pixel_val == 255:
                    return True

        return False

    def _fits(
        self, center_i, center_j, img_matrix: np.ndarray, img_shape: Tuple[int, int]
    ) -> bool:
        img_h, img_w = img_shape
        mask_h, mask_w = self.shape  # ou self.height, self.width

        h_half = mask_h // 2
        w_half = mask_w // 2

        for i in range(mask_h):
            for j in range(mask_w):
                mask_val = self.array[i][j]

                if not mask_val:
                    continue

                img_r = center_i + (i - h_half)
                img_c = center_j + (j - w_half)

                # regiões fora de borda como 0
                if img_r < 0 or img_r >= img_h or img_c < 0 or img_c >= img_w:
                    pixel_val = 0
                else:
                    pixel_val = img_matrix[img_r][img_c]

                if pixel_val != 255:
                    return False

        return True

    def get_list(self, center_i: int, center_j: int, img_data: np.ndarray) -> List:
        mask_h, mask_w = self.shape
        img_h, img_w = img_data.shape[:2]
        flat_roi = []

        half_h = mask_h // 2
        half_w = mask_w // 2

        for r in range(center_i - half_h, center_i + half_h + 1):
            for c in range(center_j - half_w, center_j + half_w + 1):
                if 0 <= r < img_h and 0 <= c < img_w:
                    flat_roi.append(img_data[r][c] - self.array[r][c])

        return flat_roi

    # TALVEZ NÃO SIRVA MAIS PARA PORRA NENHUMA. JOGAR FORA DPS
    def it_fits(
        self,
        center_i: int,
        center_j: int,
        img_t: Tuple[int, int],
        img_array: np.ndarray = np.zeros((1, 1)),
        dilatation: bool = False,
    ) -> bool:

        img_h, img_w = img_t
        mask_h, mask_w = self.shape  # ou self.height, self.width

        h_half = mask_h // 2
        w_half = mask_w // 2

        for i in range(mask_h):
            for j in range(mask_w):
                # CAPTURA DOS VALORES DA IMAGEM DE ENTRADA E MASCARA
                mask_val = self.array[i][j]

                if not mask_val:  # Equivalente a mask_val == 0 ou False
                    continue
                # posicao real na imagem
                img_r = center_i + (i - h_half)
                img_c = center_j + (j - w_half)

                # regiões fora de borda como 0
                if img_r < 0 or img_r >= img_h or img_c < 0 or img_c >= img_w:
                    pixel_val = 255
                else:
                    pixel_val = img_array[img_r][img_c]

                # AQUI É A DEFINIÇÃO DE SE O ELEMENTO ESTRUTURANTE CABE
                if dilatation:
                    if pixel_val == 0:
                        return True
                else:
                    # Se for erosão: se algum ponto ativo falhar e não for 1, rejeita.
                    if pixel_val != 0:
                        return False

        return False if dilatation else True
