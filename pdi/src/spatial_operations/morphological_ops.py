from pdi.src.core.morphology.struct_element import StructElement
from pdi.src.core.morphology.morphology import Morphology
from numba import njit
from typing import List, Tuple
import numpy as np


@njit(cache=True)
def _find_next_seed_core(remaining: np.ndarray) -> tuple[int, int]:
    img_h, img_w = remaining.shape
    for i in range(img_h):
        for j in range(img_w):
            if remaining[i, j] == 255:
                return i, j
    return -1, -1


class MorphologicalOps:
    """
    Operações morfológicas de alto nível para imagens binárias {0, 255}.
    Todas delegam para Morphology (erosion/dilation via min/max).
    """


    # já otimizada pelas alterações no core
    @classmethod
    def opening(
        cls,
        img_matrix: np.ndarray,
        struct_element: StructElement,
    ) -> np.ndarray:
        eroded = Morphology.erosion(img_matrix, struct_element)
        return Morphology.dilation(eroded, struct_element)

    # já otimizada pelas alterações no core
    @classmethod
    def closing(
        cls,
        img_matrix: np.ndarray,
        struct_element: StructElement,
    ) -> np.ndarray:
        dilated = Morphology.dilation(img_matrix, struct_element)
        return Morphology.erosion(dilated, struct_element)

    # já otimizada pelas alterações no core
    @classmethod
    def boudary_extraction(
        cls,
        img_matrix: np.ndarray,
        struct_element: StructElement,
    ) -> np.ndarray:
        eroded = Morphology.erosion(img_matrix, struct_element)
        return img_matrix - eroded

    # já otimizada pelas alterações no core
    @classmethod
    def hole_filling(
        cls,
        img_matrix: np.ndarray,
        struct_element: StructElement,
    ) -> np.ndarray:
        not_img = 255 - img_matrix

        x_matrix = np.zeros_like(img_matrix)
        x_matrix[0, :]  = not_img[0, :]
        x_matrix[-1, :] = not_img[-1, :]
        x_matrix[:, 0]  = not_img[:, 0]
        x_matrix[:, -1] = not_img[:, -1]

        while True:
            prev = x_matrix.copy()
            dilated = Morphology.dilation(x_matrix, struct_element)
            x_matrix = np.bitwise_and(dilated, not_img)
            if np.array_equal(prev, x_matrix):
                break

        holes = not_img - x_matrix
        return np.bitwise_or(holes, img_matrix)

    # Está o mais otimizada o possível para as escolhas atuais
    # de projeto. Funciona muito bem com imagens pequenas e com
    # poucos detalhes, mas muito mal em imagens complexas.
    # Acho que cabe deixar documentado para o usuário selecionar
    # com cuidado quais imagens usar nos filtros mais pesados.
    @classmethod
    def connected_components_extraction(
        cls,
        img: np.ndarray,
        struct_element: StructElement,
    ) -> List[Tuple[int, np.ndarray]]:
        """Extrai componentes conexos (valor 255) usando dilatação condicional."""
        remaining = np.ascontiguousarray((img > 0).astype(np.uint8) * 255)
        components: List[Tuple[int, np.ndarray]] = []
        label = 1
        # se_arr = struct_element.array

        while True:
            seed_r, seed_c = _find_next_seed_core(remaining)
            if seed_r < 0:
                break

            component = np.zeros_like(remaining)
            component[seed_r, seed_c] = 255

            while True:
                prev_component = component
                dilated = Morphology.dilation(component, struct_element)
                component = np.bitwise_and(dilated, remaining)
                if np.array_equal(component, prev_component):
                    break

            components.append((label, component))
            remaining = np.bitwise_and(remaining, np.bitwise_not(component))
            label += 1

        return components

    @classmethod
    def convex_hull(cls, img_matrix: np.ndarray) -> np.ndarray:
        struct_elements = StructElement.convexhull_sequence()
        result_matrix = img_matrix.copy()

        while True:
            result_prev = result_matrix.copy()

            for SE in struct_elements:
                D = result_matrix.copy()

                while True:
                    D_prev = D.copy()
                    hormiss = Morphology.hit_or_miss_full(D, SE)
                    D = np.bitwise_or(hormiss, D)
                    if np.array_equal(D, D_prev):
                        break

                result_matrix = np.bitwise_or(result_matrix, D)

            if np.array_equal(result_matrix, result_prev):
                break

        return result_matrix

    @classmethod
    def thinning(
        cls,
        img_matrix: np.ndarray,
        max_iterations: int = None,
    ) -> np.ndarray:
        struct_elements = StructElement.thinning_sequence()
        result_matrix = img_matrix.copy()
        iteration = 0

        while True:
            result_prev = result_matrix.copy()

            for es in struct_elements:
                hitormiss = Morphology.hit_or_miss_full(result_matrix, es)
                result_matrix = np.bitwise_and(result_matrix, ~hitormiss)

            iteration += 1
            if np.array_equal(result_matrix, result_prev):
                break
            if max_iterations is not None and iteration >= max_iterations:
                break

        return result_matrix

    @classmethod
    def skeleton(cls, img_matrix: np.ndarray) -> np.ndarray:
        matrix_erode = img_matrix.copy()
        Union_Sk = np.zeros_like(img_matrix)
        kernel = StructElement.from_type(StructElement.SQUARE, 3)
        components = []

        while np.any(matrix_erode > 0):
            opened = cls.opening(matrix_erode, kernel)
            Sk_A = np.bitwise_and(matrix_erode, ~opened)
            components.append(Sk_A)
            Union_Sk = np.bitwise_or(Union_Sk, Sk_A)
            matrix_erode = Morphology.erosion(matrix_erode, kernel)

        return {
            "skeleton": Union_Sk,
            "components": components,
        }


    # já otimizada pelas alterações no core
    @classmethod
    def pruning(
        cls,
        img_matrix: np.ndarray,
        iterations: int = 3,
    ) -> np.ndarray:
        H = StructElement.from_type(StructElement.SQUARE, 3)

        # X1: afinamento limitado a N iterações
        result_matrix = cls.thinning(img_matrix, max_iterations=iterations)

        # X2: endpoints que sobraram em X1
        struct_elements = StructElement.pruning_sequence()
        endpoints = np.zeros_like(img_matrix)
        for SE in struct_elements:
            hitormiss = Morphology.hit_or_miss_full(result_matrix, SE)
            endpoints = np.bitwise_or(endpoints, hitormiss)

        # X3: reconecta endpoints ao objeto original
        for _ in range(iterations):
            endpoints = Morphology.dilation(endpoints, H)
            endpoints = np.bitwise_and(endpoints, img_matrix)

        # X4: une esqueleto podado com endpoints reconectados
        return np.bitwise_or(result_matrix, endpoints)
    
    # --- Operações grayscale (também funcionam para binária) ---

    # já otimizada pelas alterações no core
    @classmethod
    def morphological_gradient(
        cls,
        img_matrix: np.ndarray,
        kernel: StructElement,
    ) -> np.ndarray:
        dilated = Morphology.dilation(img_matrix, kernel)
        eroded  = Morphology.erosion(img_matrix, kernel)
        return dilated.astype(np.int16) - eroded.astype(np.int16)

    # já otimizada pelas alterações no core
    @classmethod
    def top_hat_transform(
        cls,
        img_matrix: np.ndarray,
        kernel: StructElement,
    ) -> np.ndarray:
        """White top-hat: img - opening(img). Realça picos claros."""
        opening = cls.opening(img_matrix, kernel)
        return img_matrix - opening

    # já otimizada pelas alterações no core
    @classmethod
    def bottom_hat_transform(
        cls,
        img_matrix: np.ndarray,
        kernel: StructElement,
    ) -> np.ndarray:
        """Black top-hat: closing(img) - img. Realça vales escuros."""
        closing = cls.closing(img_matrix, kernel)
        return closing - img_matrix

    # já otimizada pelas alterações no core
    @classmethod
    def granulometry(
        cls,
        img_matrix: np.ndarray,
        kernel_sequence: List[StructElement],
    ) -> List[float]:
        reference_sum = img_matrix.sum()
        curve = []
        for kernel in kernel_sequence:
            opened = cls.opening(img_matrix, kernel)
            current_sum = opened.sum()
            curve.append((reference_sum - current_sum) / reference_sum * 100)
        return curve

    # já otimizada pelas alterações no core
    @classmethod
    def alternate_sequential_filter(
        cls,
        img_matrix: np.ndarray,
        kernel_sequence: List[StructElement],
    ) -> np.ndarray:
        result = img_matrix.copy()
        for kernel in kernel_sequence:
            result = cls.opening(result, kernel)
            result = cls.closing(result, kernel)
        return result
