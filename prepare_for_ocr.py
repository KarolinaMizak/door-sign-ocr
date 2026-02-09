
import cv2 # do konwersji barw, filtracji, poprawy kontrastu
import numpy as np # do tworzenia macierzy, pracy na tablicy pikseli 

def prepare_for_ocr(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) # konwersja do skali szarości 
    gray = cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50) # filtr bilateralny - redukcja szumu
                                                                        # zachowanie krawędzi liter
    # lokalna normalizacja kontrastu (CLAHE) - poprawi kontrast liter względem tła 
    clahe = cv2.createCLAHE(
        clipLimit=1.5,
        tileGridSize=(8, 8)
    )
    contrast = clahe.apply(gray) # zastosowanie CLAHE
    # zdefiniowanie maski wyostrzającej - filtr splotowy 
    sharpen_kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])
    sharpened = cv2.filter2D(contrast, -1, sharpen_kernel) # zastosowanie wyostrzenia 

    return sharpened
