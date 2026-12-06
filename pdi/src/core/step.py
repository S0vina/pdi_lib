from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
import numpy as np


# Classe complementar para facil verificação do estado de cada
# comparação
class StageKind(str, Enum):
    POSITION = "position"  # SE se moveu e tem nova origem
    FIT_CHECK = "fit_check"  # Para erosao e dilatacao: O SE encaixou?
    HIT_CHECK = "hit_check"  # Para hit-or-miss: Deu hit or miss?
    MISS_CHECK = "miss_check"  # hit-or-miss: did SE miss?
    WRITE = "write"  # Pixel da imagem foi sobrescrevido/alterado
    COMPLETE = "complete"  # Algoritmo finalizou. Imagem de saida


@dataclass
class MorphStep:
    # info do estado da iteração
    stage: StageKind
    position: tuple[int, int]  # (linha, coluna)
    current_output: np.ndarray  # imagem de saida - de cada iteração

    # info da vizinhança - zoom da imagem
    neighborhood: list[int] = field(default_factory=list)
    # flat intensity values under SE — from get_flat_roi
    # empty on POSITION and COMPLETE stages

    # Array do elemento estrturante - read-only
    se_array: np.ndarray | None = None

    # info da decisão atual
    decision: bool | None = None
    # True/False para _FIT, _HIT, _HIT_OR_MISS
    # None para POSITION, WRITE, COMPLETE

    # label para o display
    label: str = ""
    # ex: "Fit check at (3, 4) → True"
    # a classe generator cria a label; ui exibe

    # Com essa classe inteira montada, temos tudo necessário para
    # Uma exibição por iteração

    class FilterStep:
        pass

    class ReconstructorStep:
        pass
