from typing import List, Generator
from numba import njit
import numpy as np
from .struct_element import StructElement
from ..step import MorphStep, StageKind


# njit significa que nenhuma referência será feita a python.
# Se não conseguir compilar (por conta de algum tipo imcompatível),
# ele lança um erro.
@njit(cache=True)
def _erosion_core(img: np.ndarray, kernel: np.ndarray, out: np.ndarray) -> np.ndarray:
    img_h, img_w = img.shape
    kh, kw = kernel.shape
    half_h, half_w = kh // 2, kw // 2

    for i in range(img_h):
        for j in range(img_w):
            min_val = 255
            for ki in range(kh):
                for kj in range(kw):
                    if not kernel[ki][kj]:
                        continue
                    r = i + ki - half_h
                    c = j + kj - half_w
                    val = int(img[r][c]) if 0 <= r < img_h and 0 <= c < img_w else 0
                    if val < min_val:
                        min_val = val
            out[i, j] = min_val

    # aqui passamos a matriz out e retornamos ela modificada pois,
    # se criarmos ela aqui dentro, serão necessárias muitas alo
    # cacoes de memória, o que deixaria tudo mais lento
    return out


@njit(cache=True)
def _dilatation_core(
    img: np.ndarray, kernel: np.ndarray, out: np.ndarray
) -> np.ndarray:
    img_h, img_w = img.shape
    kh, kw = kernel.shape
    half_h, half_w = kh // 2, kw // 2

    for i in range(img_h):
        for j in range(img_w):
            max_val = 0
            for ki in range(kh):
                for kj in range(kw):
                    if not kernel[ki][kj]:
                        continue
                    r = i + (half_h - ki)
                    c = j + (half_w - kj)
                    val = int(img[r][c]) if 0 <= r < img_h and 0 <= c < img_w else 0
                    if val > max_val:
                        max_val = val
            out[i][j] = max_val

    return out


class Morphology:
    """
    Morfologia unificada para imagens binárias {0, 255} e grayscale [0, 255].

    Convenção: objeto = 255, fundo = 0.
    Padding:   zero-padding — pixels fora dos limites são tratados como 0 (fundo).

    erosion:  min local sob o elemento estruturante
    dilation: max local sob o elemento estruturante
    """

    @classmethod
    def erosion(cls, img: np.ndarray, kernel: StructElement) -> np.ndarray:
        """Erosão por mínimo local. Funciona para binária e grayscale."""
        out = np.zeros_like(img)
        out = _erosion_core(img, kernel.array, out)
        return out

    @classmethod
    def dilation(cls, img: np.ndarray, kernel: StructElement) -> np.ndarray:
        """Dilatação por máximo local. Funciona para binária e grayscale."""
        out = np.zeros_like(img)
        out = _dilatation_core(img, kernel.array, out)
        return out

    @classmethod
    def erosion_steps(cls, img: np.ndarray, kernel: StructElement) -> Generator:
        """Erosão pixel a pixel — yield por pixel processado.
        Stages: POSITION → FIT_CHECK → WRITE.
        out começa como cópia da original: pixels não visitados mantêm valor original."""
        img_h, img_w = img.shape
        kh, kw = kernel.shape
        half_h, half_w = kh // 2, kw // 2
        out = img.copy()   # ← original visível enquanto o SE percorre

        for i in range(img_h):
            for j in range(img_w):
                # extrai ROI como ndarray 2D (kh x kw) com zero-padding
                roi = np.zeros((kh, kw), dtype=np.uint8)
                min_val = 255
                for ki in range(kh):
                    for kj in range(kw):
                        r = i + ki - half_h
                        c = j + kj - half_w
                        pval = int(img[r][c]) if 0 <= r < img_h and 0 <= c < img_w else 0
                        roi[ki, kj] = pval
                        if kernel.array[ki][kj] and pval < min_val:
                            min_val = pval

                # SE se posicionou
                yield MorphStep(
                    stage=StageKind.POSITION,
                    position=(i, j),
                    current_output=out.copy(),
                    se_array=kernel.array,
                    label=f"SE em ({i},{j})",
                )

                # verifica se encaixou (min == 255 para binária, qualquer valor para gray)
                fit = min_val > 0
                yield MorphStep(
                    stage=StageKind.FIT_CHECK,
                    position=(i, j),
                    current_output=out.copy(),
                    neighborhood=roi,
                    se_array=kernel.array,
                    decision=fit,
                    label=f"Fit check ({i},{j}) → {fit} | min={min_val}",
                )

                out[i][j] = min_val

                # pixel escrito
                yield MorphStep(
                    stage=StageKind.WRITE,
                    position=(i, j),
                    current_output=out.copy(),
                    se_array=kernel.array,
                    label=f"Write ({i},{j}) ← {min_val}",
                )

        yield MorphStep(
            stage=StageKind.COMPLETE,
            position=(-1, -1),
            current_output=out.copy(),
            label="Erosão completa",
        )

    @classmethod
    def dilation_steps(cls, img: np.ndarray, kernel: StructElement) -> Generator:
        """Dilatação pixel a pixel — yield por pixel processado.
        Stages: POSITION → FIT_CHECK → WRITE.
        out começa como cópia da original: pixels não visitados mantêm valor original."""
        img_h, img_w = img.shape
        kh, kw = kernel.shape
        half_h, half_w = kh // 2, kw // 2
        out = img.copy()   # ← original visível enquanto o SE percorre

        for i in range(img_h):
            for j in range(img_w):
                # extrai ROI como ndarray 2D (kh x kw) com zero-padding
                roi = np.zeros((kh, kw), dtype=np.uint8)
                max_val = 0
                for ki in range(kh):
                    for kj in range(kw):
                        r = i + (half_h - ki)
                        c = j + (half_w - kj)
                        pval = int(img[r][c]) if 0 <= r < img_h and 0 <= c < img_w else 0
                        roi[ki, kj] = pval
                        if kernel.array[ki][kj] and pval > max_val:
                            max_val = pval

                yield MorphStep(
                    stage=StageKind.POSITION,
                    position=(i, j),
                    current_output=out.copy(),
                    se_array=kernel.array,
                    label=f"SE em ({i},{j})",
                )

                hit = max_val > 0
                yield MorphStep(
                    stage=StageKind.HIT_CHECK,
                    position=(i, j),
                    current_output=out.copy(),
                    neighborhood=roi,
                    se_array=kernel.array,
                    decision=hit,
                    label=f"Hit check ({i},{j}) → {hit} | max={max_val}",
                )

                out[i][j] = max_val

                yield MorphStep(
                    stage=StageKind.WRITE,
                    position=(i, j),
                    current_output=out.copy(),
                    se_array=kernel.array,
                    label=f"Write ({i},{j}) ← {max_val}",
                )

        yield MorphStep(
            stage=StageKind.COMPLETE,
            position=(-1, -1),
            current_output=out.copy(),
            label="Dilatação completa",
        )

    @classmethod
    def hit_or_miss_complete(
        cls,
        img_matrix: np.ndarray,
        D: np.ndarray,
        W: np.ndarray,
    ) -> dict:
        # valida que D está contido em W
        if np.any((D == 1) & (W == 0)):
            raise ValueError("D must be contained in W — every 1 in D must be 1 in W")

        # valida que W e D são {0, 1}
        if not np.all(np.isin(D, [0, 1])) or not np.all(np.isin(W, [0, 1])):
            raise ValueError("D and W must contain only 0 and 1")

        # monta B1 e B2
        b1_array = (D == 1)         # onde testar objeto
        b2_array = ((W - D) == 1)   # fundo local = W - D
        kh, kw = D.shape
        b1 = StructElement(b1_array, None, None, kh, kw)
        b2 = StructElement(b2_array, None, None, kh, kw)

        # estados intermediários
        img_bin = (img_matrix > 0).astype(np.uint8)
        not_img = (1 - img_bin).astype(np.uint8)

        erosion_D  = cls.erosion(img_bin * 255, b1)   # A⊖D
        erosion_WD = cls.erosion(not_img * 255, b2)   # Aᶜ⊖(W-D)

        result = np.bitwise_and(
            (erosion_D  > 0).astype(np.uint8),
            (erosion_WD > 0).astype(np.uint8),
        ) * 255

        return {
            "A":          img_matrix,
            "erosion_D":  erosion_D,
            "erosion_WD": erosion_WD,
            "result":     result.astype(np.uint8),
        }

    @classmethod
    def hit_or_miss_full(
        cls,
        img_matrix: np.ndarray,
        es: np.ndarray,
    ) -> np.ndarray:
        # valida que es contém apenas -1, 0 e 1
        if not np.all(np.isin(es, [-1, 0, 1])):
            raise ValueError("es must contain only -1, 0 and 1")

        # separa B1 e B2 internamente
        kh, kw = es.shape
        b1 = StructElement((es == 1), None, None, kh, kw)
        b2 = StructElement((es == 0), None, None, kh, kw)

        img_bin = (img_matrix > 0).astype(np.uint8)
        not_img = (1 - img_bin).astype(np.uint8)

        first_match  = cls.erosion(img_bin * 255, b1)
        second_match = cls.erosion(not_img * 255, b2)

        result = np.bitwise_and(
            (first_match > 0).astype(np.uint8),
            (second_match > 0).astype(np.uint8),
        )
        return (result * 255).astype(np.uint8)

    @classmethod
    def hit_or_miss_full_steps(
        cls,
        img_matrix: np.ndarray,
        es: np.ndarray,
    ) -> dict:
        """Versão com estados intermediários do hit_or_miss_full.
        Campos: es, erosion_b1, erosion_b2, result."""
        if not np.all(np.isin(es, [-1, 0, 1])):
            raise ValueError("es must contain only -1, 0 and 1")

        kh, kw = es.shape
        b1 = StructElement((es == 1), None, None, kh, kw)
        b2 = StructElement((es == 0), None, None, kh, kw)

        img_bin = (img_matrix > 0).astype(np.uint8)
        not_img = (1 - img_bin).astype(np.uint8)

        erosion_b1 = cls.erosion(img_bin * 255, b1)
        erosion_b2 = cls.erosion(not_img * 255, b2)

        result = np.bitwise_and(
            (erosion_b1 > 0).astype(np.uint8),
            (erosion_b2 > 0).astype(np.uint8),
        )

        return {
            "es":         es,
            "erosion_b1": erosion_b1,
            "erosion_b2": erosion_b2,
            "result":     (result * 255).astype(np.uint8),
        }

    @classmethod
    def opening_steps(cls, img: np.ndarray, kernel: StructElement) -> Generator:
        """
        Abertura = erosão seguida de dilatação.
        Emite todos os steps da erosão (marcados com label 'Opening — Erosão')
        e depois todos os steps da dilatação (label 'Opening — Dilatação').
        """
        # --- fase 1: erosão ---
        eroded = None
        for step in cls.erosion_steps(img, kernel):
            eroded = step.current_output
            yield MorphStep(
                stage=step.stage,
                position=step.position,
                current_output=step.current_output,
                neighborhood=step.neighborhood,
                se_array=step.se_array,
                decision=step.decision,
                label=f"Opening — Erosão | {step.label}",
            )

        # --- fase 2: dilatação sobre o resultado da erosão ---
        for step in cls.dilation_steps(eroded, kernel):
            yield MorphStep(
                stage=step.stage,
                position=step.position,
                current_output=step.current_output,
                neighborhood=step.neighborhood,
                se_array=step.se_array,
                decision=step.decision,
                label=f"Opening — Dilatação | {step.label}",
            )

    @classmethod
    def closing_steps(cls, img: np.ndarray, kernel: StructElement) -> Generator:
        """
        Fechamento = dilatação seguida de erosão.
        Emite todos os steps da dilatação e depois da erosão.
        """
        # --- fase 1: dilatação ---
        dilated = None
        for step in cls.dilation_steps(img, kernel):
            dilated = step.current_output
            yield MorphStep(
                stage=step.stage,
                position=step.position,
                current_output=step.current_output,
                neighborhood=step.neighborhood,
                se_array=step.se_array,
                decision=step.decision,
                label=f"Closing — Dilatação | {step.label}",
            )

        # --- fase 2: erosão sobre o resultado da dilatação ---
        for step in cls.erosion_steps(dilated, kernel):
            yield MorphStep(
                stage=step.stage,
                position=step.position,
                current_output=step.current_output,
                neighborhood=step.neighborhood,
                se_array=step.se_array,
                decision=step.decision,
                label=f"Closing — Erosão | {step.label}",
            )