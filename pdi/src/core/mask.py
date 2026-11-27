from typing import List, Self, Tuple
import numpy as np


class Mask:
    """
    Classe para abstrair a construção, manipulação, deslocamento
    e uso dos kernels.

    Parâmetros
    ----------
    array
        Matriz que representa o kernel.
    mt
        "Mask_Type" ou o tipo da mascara instanciada.
    mn
        "mask_neighboorhood" ou o tipo de vizinhança da mascara
        instanciada.
    h : int
        A altura da mascara.
    w : int
        A largura da mascara.

    Atributos
    ---------
    LOW_PASS : str
        Identificador para filtro de passa-baixa
    GAUSSIAN : str
        Identificador para filtro gaussiano
    LAPLASSIAN : str
        Identificador para filtro Laplaciano
    FOUR_NEIGHBOR : str
        Identificador para mascaras com conectividade/vizinhança 4
    EIGHT_NEIGHBOR : str
        Identificador para mascaras com conectividade/vizinhança 8
    shape : Tupla de inteiros
        Dimensões (Altura, Largura) da mascara atual (Read Only)

    Métodos
    -------
    any_shape(mask_type, mask_neighbor, height, width, weight)
        Instancia um objeto do tipo "Mask" com qualquer forma.
    from_type(mask_type, mask_neighbor, n)
        Instancia um objeto do tipo "Mask" de acordo com o tipo
        Passado via Identificador.
    it_fits(center_i, center_j, img_t)
        Verifica se o kernel atual "encaixa" na posição da imagem
        passada por argumento.
    dot_product(i, j, img_data,img_shape, float_type)
        Realiza o produto escalar entre os valores do kerel e
        os valores da região de interesse da imagem.
    get_list(center_i, center_j, img_data)
        Retorna uma lista com os níveis de intensidade da imagem
        na região de interesse.
    get_local_variance(i, j, img_data, img_shape, local_avarage)
        Retorna a variância dos níveis de intensidade da imagem na
        região de interesse.
    flip(mask)
        Retorna uma cópia transposta da matriz (kernel) atual.
    """

    LOW_PASS = "low_pass"
    GAUSSIAN = "gaussian"
    LAPLASSIAN = "laplassian"
    FOUR_NEIGHBOR = "4_neighbor"
    EIGHT_NEIGHBOR = "8-neighbor"

    def __init__(self, array, mt, mn, h: int, w: int):
        self.array = array
        self.mask_type = mt
        self.mask_neighbor = mn
        self.height = h
        self.width = w

    @property
    def shape(self):
        return (self.height, self.width)

    @classmethod
    def any_shape(
        cls,
        mask_type,
        mask_neighboor=None,
        height: int = -1,
        width: int = -1,
        weight: float = 0,
    ) -> Self:
        """
        Retorna um objeto do tipo mascara com qualquer formato e
        peso.

        Parâmetros
        ----------
            mask_type
                Define o tipo da mascara.
            mask_neighboor
                Define o tipo de conectividade (Padrão `None`).
            height : int
                Define a altura da mascara.
            width : int
                Define a largura da mascara.
            weight : float
                Define o peso da mascara.

        Retornos
        --------
            Um objeto do tipo "Mask".
        """

        if height < 0 or width < 0:
            raise ValueError("height and width values should be greater than 0")

        array = np.full((height, width), weight)

        return cls(array, mask_type, mask_neighboor, height, width)

    @classmethod
    def from_type(cls, mask_type, mask_neighbor, n: int = 3) -> Self:
        """
        Instancia um objeto do tipo "Mask" a partir de um tipo
        definido.

        Parâmetros
        ----------
            mask_type
                Define o tipo da mascara.
            mask_neighboor
                Define a conectividade da mascara.
            n : int
                Define a altura e largura da mascara (Padrão = 3).

        Retornos
        --------
            Uma instancia do tipo "Mask" definida pelo seu tipo.
        """

        if mask_type is None:
            raise ValueError("mask type should be specified")

        if mask_neighbor is None:
            raise ValueError("should specify what neighborhood is taken")

        if n % 2 != 1:
            raise ValueError("a pair mask is not implemented in this lib")

        if mask_type == cls.LOW_PASS:
            center = n // 2

            if mask_neighbor == cls.FOUR_NEIGHBOR:
                weight = 1.0 / (2 * n - 1)
                kernel = cls.any_shape(mask_type, mask_neighbor, n, n, 0)
                kernel_h, kernel_w = kernel.shape

                for i in range(kernel_h):
                    for j in range(kernel_w):
                        if i == center or j == center:
                            kernel.array[i][j] = weight

                return kernel

            if mask_neighbor == cls.EIGHT_NEIGHBOR:
                weight = 1.0 / (n * n)
                kernel = cls.any_shape(mask_type, mask_neighbor, n, n, weight)

                return kernel

        if mask_type == cls.GAUSSIAN:
            pass

        if mask_type == cls.LAPLASSIAN:
            instance = cls.any_shape(mask_type, mask_neighbor, n, n, 1)
            center_index = n // 2

            # laplassian with 4 neighbor
            if mask_neighbor == cls.FOUR_NEIGHBOR:
                instance.array[center_index][center_index] = -4

                for i in range(n):
                    for j in range(n):
                        if i == center_index and j == center_index:
                            continue

                        if i == center_index or j == center_index:
                            instance.array[i][j] = 0

            if mask_neighbor == cls.EIGHT_NEIGHBOR:
                instance.array[center_index][center_index] = -8

            return instance

        raise ValueError(f"Unknown mask type: {mask_type}")

    def it_fits(self, center_i: int, center_j: int, img_t: Tuple[int, int]) -> bool:
        """
        Verifica se a mascara cabe no pixel processado atualmente
        da imagem.

        Parâmetros
        ----------
            center_i : int
                A linha de referência da imagem para a mascara
                operar.
            center_j : int
                A coluna de referência da imagem para a mascara
                operar.
            img_t : Tupla de inteiros
                A forma da imagem.

        Retornos
        --------
            booleano
                True caso a imagem caiba na região de interesse e
                False, caso contrário.
        """

        img_h, img_w = img_t
        mask_h, mask_w = self.shape  # ou self.height, self.width

        h_half = mask_h // 2
        w_half = mask_w // 2

        # Verifica limites superiores e esquerdos
        if center_i - h_half < 0 or center_j - w_half < 0:
            return False

        # Verifica limites inferiores e direitos
        if center_i + h_half >= img_h or center_j + w_half >= img_w:
            return False

        return True

    def dot_product(
        self,
        i: int,
        j: int,
        img_data: np.ndarray,
        img_shape: Tuple[int, int],
        float_type: bool = False,
    ):
        """
        Calcula o produto escalar entre a mascara e a região
        de interesse da imagem.

        Parâmetros
        ----------
            i : int
                Linha da imagem de referência para a mascara operar.
            j : int
                Coluna da imagem de referência para a mascara operar.
            img_data : np.ndarray
                Matriz com os níveis de intensidades da imagem.
            img_shape : Tupla de inteiros
                Forma da imagem.
            float_type : bool
                Retorna o resultado como float caso True (padrão = False)

        Retornos
        --------
            img[i][j] : int
                Nível de intensidade original da imagem daquele
                pixel caso a mascara não encaixe.

            val : int ou float
                Novo nível de intensidade calculado pelo produto
                escalar.
        """

        # Calcula o deslocamento (offset) do centro
        h_half = self.height // 2
        w_half = self.width // 2

        if self.it_fits(i, j, img_shape):
            roi = img_data[i - h_half : i + h_half + 1, j - w_half : j + w_half + 1]

            if roi.shape == (self.height, self.width):
                val = round(min(255, max(0, np.sum(roi * self.array))))

                if not float_type:
                    return int(val)

                return val

            return -1

        return img_data[i][j]

    def get_list(self, center_i: int, center_j: int, img_data: np.ndarray) -> List:
        """
        Extrai os valores da vizinhança da imagem centrada em uma posição como lista.

        Parâmetros
        ----------
        center_i : int
            Linha central na matriz da imagem.
        center_j : int
            Coluna central na matriz da imagem.
        img_data : numpy.ndarray
            Matriz que representa os dados da imagem.

        Retornos
        --------
        flat_roi : List
            lista com os níveis de intensidade da imagem que o
            kernel cobre.
        """

        mask_h, mask_w = self.shape
        flat_roi = []

        half_h = mask_h // 2
        half_w = mask_w // 2

        for r in range(center_i - half_h, center_i + half_h + 1):
            for c in range(center_j - half_w, center_j + half_w + 1):
                flat_roi.append(img_data[r][c])

        return flat_roi

    def get_local_variance(
        self,
        i: int,
        j: int,
        img_data: np.ndarray,
        img_shape: Tuple[int, int],
        local_avarage: float,
    ):
        """
        Calcula a variância local (região de interesse)

        Parâmetros
        ----------
            i : int
                Linha central na matriz da imagem.
            j : int
                Coluna central na matriz da imagem.
            img_data : np.ndarray
                Matriz com os níveis de intensidade da imagem.
            img_shape : Tupla de inteiros
                Forma da matriz da imagem.
            local_avarage : float
                Média local (região de intenresse).

        Retornos
        --------
            variance : float
                Variância local da região de interesse atual da
                imagem.
        """

        if self.mask_type != self.LOW_PASS:
            raise ValueError(
                "The mask type should be a low_pass for calculate the avarege"
            )

        squared_avg = local_avarage**2
        avg_of_squares = self.dot_product(i, j, img_data, img_shape, float_type=True)

        variance = max(0, avg_of_squares - squared_avg)
        return variance

    @classmethod
    def flip(cls, mask: Self) -> Self:
        """
        Transpoẽ a mascara passa por parâmetro.

        Parâmetros
        ----------
        mask : Mask
            Mascara que se deseja ser transposta.

        Retornos
        --------
        flip_mask : Mask
            Mascara transposta
        """

        mask_h, mask_w = mask.shape
        array = np.zeros((mask_h, mask_w))
        for i in range(mask_h):
            for j in range(mask_w):
                array[i][j] = mask.array[mask_h - i - 1][mask_w - j - 1]

        return cls(array, mask.mask_type, mask.mask_neighbor, mask_h, mask_w)
