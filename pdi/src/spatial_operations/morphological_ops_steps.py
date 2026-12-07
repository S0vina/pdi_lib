from pdi.src.core.morphology.morphology import Morphology
from pdi.src.core.morphology.struct_element import StructElement
from pdi.src.core.step import MorphStep, StageKind
from pdi.src.spatial_operations.morphological_ops import MorphologicalOps
from typing import Generator
import numpy as np


class MorphologicalOpsSteps:
    """Versões com estados intermediários das operações de MorphologicalOps, para animação."""

    @classmethod
    def hole_filling_steps(
        cls,
        img_matrix: np.ndarray,
        struct_element: StructElement,
    ) -> Generator:
        """Yield por iteração do loop de dilatação condicional (Eq. 9.5-2)."""
        not_img = 255 - img_matrix
        x_matrix = np.zeros_like(img_matrix)
        x_matrix[0, :]  = not_img[0, :]
        x_matrix[-1, :] = not_img[-1, :]
        x_matrix[:, 0]  = not_img[:, 0]
        x_matrix[:, -1] = not_img[:, -1]

        k = 0
        while True:
            prev = x_matrix.copy()
            dilated = Morphology.dilation(x_matrix, struct_element)
            x_matrix = np.bitwise_and(dilated, not_img)
            converged = np.array_equal(prev, x_matrix)
            yield MorphStep(
                stage=StageKind.ITERATION,
                position=(-1, -1),
                current_output=x_matrix.copy(),
                iteration_k=k,
                converged=converged,
                extra={"not_img": not_img, "dilated": dilated},
                label=f"Hole filling k={k} {'(convergiu)' if converged else ''}",
            )
            if converged:
                break
            k += 1

    @classmethod
    def connected_components_steps(
        cls,
        img_matrix: np.ndarray,
        struct_element: StructElement,
    ) -> Generator:
        """Yield por iteração de propagação de cada componente (Eq. 9.5-3)."""
        remaining = img_matrix.copy()
        label = 1
        img_h, img_w = img_matrix.shape

        while True:
            seed = None
            for i in range(img_h):
                for j in range(img_w):
                    if remaining[i][j] == 255:
                        seed = (i, j)
                        break
                if seed:
                    break
            if seed is None:
                break

            D = np.zeros_like(img_matrix)
            D[seed] = 255
            k = 0
            while True:
                D_prev = D.copy()
                dilated = Morphology.dilation(D, struct_element)
                D = np.bitwise_and(dilated, remaining)
                converged = np.array_equal(D, D_prev)
                yield MorphStep(
                    stage=StageKind.ITERATION,
                    position=(-1, -1),
                    current_output=D.copy(),
                    iteration_k=k,
                    converged=converged,
                    extra={"label": label, "seed": seed, "remaining": remaining.copy()},
                    label=f"Componente {label} k={k} seed={seed}",
                )
                if converged:
                    break
                k += 1

            remaining = np.bitwise_and(remaining, ~D)
            label += 1

    @classmethod
    def convex_hull_steps(cls, img_matrix: np.ndarray) -> Generator:
        """Yield por ES por ciclo (Eq. 9.5-4/9.5-5)."""
        struct_elements = StructElement.convexhull_sequence()
        result_matrix = img_matrix.copy()
        k = 0

        while True:
            result_prev = result_matrix.copy()
            for se_idx, SE in enumerate(struct_elements):
                D = result_matrix.copy()
                while True:
                    D_prev = D.copy()
                    hm = Morphology.hit_or_miss_full_steps(D, SE)
                    D = np.bitwise_or(hm["result"], D)
                    if np.array_equal(D, D_prev):
                        break
                result_matrix = np.bitwise_or(result_matrix, D)
                yield MorphStep(
                    stage=StageKind.ITERATION,
                    position=(-1, -1),
                    current_output=result_matrix.copy(),
                    se_array=SE,
                    iteration_k=k,
                    se_index=se_idx,
                    converged=False,
                    extra={"hm_erosion_b1": hm["erosion_b1"], "hm_erosion_b2": hm["erosion_b2"]},
                    label=f"Convex hull k={k} SE={se_idx}",
                )
            if np.array_equal(result_matrix, result_prev):
                yield MorphStep(
                    stage=StageKind.COMPLETE,
                    position=(-1, -1),
                    current_output=result_matrix.copy(),
                    iteration_k=k,
                    converged=True,
                    label=f"Convex hull convergiu em k={k}",
                )
                break
            k += 1

    @classmethod
    def thinning_steps(
        cls,
        img_matrix: np.ndarray,
        max_iterations: int = None,
    ) -> Generator:
        """Yield por ES por ciclo (Eq. 9.5-6/9.5-8)."""
        struct_elements = StructElement.thinning_sequence()
        result_matrix = img_matrix.copy()
        iteration = 0

        while True:
            result_prev = result_matrix.copy()
            for se_idx, es in enumerate(struct_elements):
                hm = Morphology.hit_or_miss_full_steps(result_matrix, es)
                before = result_matrix.copy()
                result_matrix = np.bitwise_and(result_matrix, ~hm["result"])
                removed = np.bitwise_and(before, ~result_matrix)
                yield MorphStep(
                    stage=StageKind.ITERATION,
                    position=(-1, -1),
                    current_output=result_matrix.copy(),
                    se_array=es,
                    iteration_k=iteration,
                    se_index=se_idx,
                    converged=False,
                    removed=removed,
                    extra={"hm_erosion_b1": hm["erosion_b1"], "hm_erosion_b2": hm["erosion_b2"]},
                    label=f"Thinning k={iteration} SE={se_idx}",
                )
            iteration += 1
            converged = np.array_equal(result_matrix, result_prev)
            if converged or (max_iterations is not None and iteration >= max_iterations):
                yield MorphStep(
                    stage=StageKind.COMPLETE,
                    position=(-1, -1),
                    current_output=result_matrix.copy(),
                    iteration_k=iteration,
                    converged=True,
                    label=f"Thinning convergiu em k={iteration}",
                )
                break

    @classmethod
    def skeleton_steps(cls, img_matrix: np.ndarray) -> Generator:
        """Yield por linha k da tabela Fig. 9.24 (Eq. 9.5-11/9.5-12)."""
        matrix_erode = img_matrix.copy()
        Union_Sk = np.zeros_like(img_matrix)
        kernel = StructElement.from_type(StructElement.SQUARE, 3)
        k = 0

        while np.any(matrix_erode > 0):
            opened = MorphologicalOps.opening(matrix_erode, kernel)
            Sk = np.bitwise_and(matrix_erode, ~opened)
            Union_Sk = np.bitwise_or(Union_Sk, Sk)
            next_erode = Morphology.erosion(matrix_erode, kernel)
            converged = not np.any(next_erode > 0)
            yield MorphStep(
                stage=StageKind.COMPLETE if converged else StageKind.ITERATION,
                position=(-1, -1),
                current_output=Union_Sk.copy(),
                iteration_k=k,
                converged=converged,
                extra={
                    "eroded":       matrix_erode.copy(),
                    "opened":       opened.copy(),
                    "Sk":           Sk.copy(),
                    "union_so_far": Union_Sk.copy(),
                },
                label=f"Skeleton k={k} {'(convergiu)' if converged else ''}",
            )
            matrix_erode = next_erode
            k += 1

    @classmethod
    def pruning_steps(
        cls,
        img_matrix: np.ndarray,
        iterations: int = 3,
    ) -> Generator:
        """Yield por fase X1→X4 (Eq. 9.5-17 a 9.5-20)."""
        H = StructElement.from_type(StructElement.SQUARE, 3)
        struct_elements = StructElement.pruning_sequence()

        # X1: afinamento limitado
        for step in cls.thinning_steps(img_matrix, max_iterations=iterations):
            yield MorphStep(
                stage=StageKind.PHASE,
                position=(-1, -1),
                current_output=step.current_output,
                iteration_k=step.iteration_k,
                phase="X1",
                converged=step.converged,
                extra={"thinning_step": step},
                label=f"Pruning X1 k={step.iteration_k}",
            )
        result_matrix = MorphologicalOps.thinning(img_matrix, max_iterations=iterations)

        # X2: detecção de endpoints
        endpoints = np.zeros_like(img_matrix)
        for SE in struct_elements:
            endpoints = np.bitwise_or(endpoints, Morphology.hit_or_miss_full(result_matrix, SE))
        yield MorphStep(
            stage=StageKind.PHASE,
            position=(-1, -1),
            current_output=endpoints.copy(),
            iteration_k=0,
            phase="X2",
            label="Pruning X2 — endpoints detectados",
        )

        # X3: dilatação condicional
        for i in range(iterations):
            endpoints = Morphology.dilation(endpoints, H)
            endpoints = np.bitwise_and(endpoints, img_matrix)
            yield MorphStep(
                stage=StageKind.PHASE,
                position=(-1, -1),
                current_output=endpoints.copy(),
                iteration_k=i,
                phase="X3",
                label=f"Pruning X3 k={i}",
            )

        # X4: resultado final
        final = np.bitwise_or(result_matrix, endpoints)
        yield MorphStep(
            stage=StageKind.COMPLETE,
            position=(-1, -1),
            current_output=final.copy(),
            iteration_k=0,
            phase="X4",
            converged=True,
            extra={"X1": result_matrix, "X3": endpoints},
            label="Pruning X4 — resultado final",
        )