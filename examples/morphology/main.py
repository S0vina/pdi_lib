from pdi import Image
from pdi import StructElement
from pdi import IntensityTransforms
from pdi import Morphology
from pdi import MorphologicalOps

if __name__ == "__main__":
    src_img = Image.get_data("../../assets/niki_lauda.jpg")

    bw_img = IntensityTransforms.threshold(src_img, src_img.shape)

    print("=== Source Image ===")
    Image.plot(bw_img)

    kernel = StructElement.from_type(StructElement.SQUARE, 3)

    dilatation_img = Morphology.dilation(bw_img, kernel)

    print("=== Dilated Image ===")
    Image.plot(dilatation_img)

    erosion_img = Morphology.erosion(bw_img, kernel)

    print("=== erosão ===")
    Image.compare(bw_img, erosion_img)

    open_img = MorphologicalOps.opening(bw_img, kernel)

    print("=== opening ===")
    Image.plot(open_img)

    close_img = MorphologicalOps.closing(bw_img, kernel)

    print("=== Closing ===")
    Image.plot(close_img)

    boundary_img = MorphologicalOps.boudary_extraction(bw_img, kernel)

    print("=== Boundary Extraction ===")
    Image.plot(boundary_img)

    # kernels = [#list of kernels for convex_hull]
    # convex_img = MorphologicalOps.convex_hull(bw_img, kernels)

    # print("=== Convex Hull ===")
    # Image.plot(convex_img)

    filling_img = MorphologicalOps.hole_filling(bw_img, kernel)

    print("=== Hole Filling ===")
    Image.plot(filling_img)

    components = MorphologicalOps.connected_components_extraction(bw_img, kernel)

    print("=== Connected Components ===")
    for c in components:
        Image.plot(c[1])

    # prunning_img = MorphologicalOps.pruning(bw_img, #lista de kernels)

    # print("=== pruning ===")
    # Image.plot(prunning_img)
