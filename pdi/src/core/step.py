from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
import numpy as np


class StageKind(str, Enum):
    POSITION   = "position"    # SE se moveu — nova origem
    FIT_CHECK  = "fit_check"   # erosão: SE encaixou?
    HIT_CHECK  = "hit_check"   # dilatação/hit-or-miss: deu hit?
    MISS_CHECK = "miss_check"  # hit-or-miss: deu miss?
    WRITE      = "write"       # pixel foi alterado
    ITERATION  = "iteration"   # frame de algoritmo iterativo (hole_filling, thinning, etc.)
    PHASE      = "phase"       # fase nomeada (X1/X2/X3/X4 do pruning)
    COMPLETE   = "complete"    # algoritmo finalizou


@dataclass
class MorphStep:
    # info do estado da iteração
    stage: StageKind
    position: tuple[int, int]   # (linha, coluna) — (-1,-1) em ITERATION/PHASE/COMPLETE
    current_output: np.ndarray  # imagem de saída no momento do yield

    # info da vizinhança — ndarray 2D (kh x kw), preenchido em FIT_CHECK e HIT_CHECK
    neighborhood: np.ndarray | None = None

    # array do elemento estruturante — read-only
    se_array: np.ndarray | None = None

    # info da decisão — True/False em FIT_CHECK, HIT_CHECK, MISS_CHECK; None nos demais
    decision: bool | None = None

    # campos para algoritmos iterativos (ITERATION e PHASE)
    iteration_k: int | None = None       # número da iteração ou fase
    phase: str | None = None             # "X1"/"X2"/"X3"/"X4" (pruning)
    se_index: int | None = None          # índice do ES na sequência
    converged: bool = False              # True no último step
    removed: np.ndarray | None = None   # pixels removidos (thinning)

    # campos extras para algoritmos específicos
    extra: dict = field(default_factory=dict)
    # usado para campos que variam por algoritmo:
    #   hole_filling  → extra = {"not_img": ..., "dilated": ...}
    #   connected_components → extra = {"label": int, "seed": (i,j), "remaining": ...}
    #   skeleton      → extra = {"eroded": ..., "opened": ..., "Sk": ..., "union_so_far": ...}
    #   convex_hull   → extra = {"hm_erosion_b1": ..., "hm_erosion_b2": ...}
    #   thinning      → extra = {"hm_erosion_b1": ..., "hm_erosion_b2": ...}

    # label para o display — criado pelo generator, exibido pela UI
    label: str = ""