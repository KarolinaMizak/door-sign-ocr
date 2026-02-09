import easyocr # import biblioteki easyocr do odczytu tekstu
import cv2 # do konwersji barw
import numpy as np # do obsługi obrazu jaki tablica pikseli 

_reader = easyocr.Reader(["pl", "en"], gpu=False, verbose=False) # inicjalizacja obiektu OCR 


def ocr_single_image(img_gray: np.ndarray) -> str:
    if img_gray.ndim == 2: # sprawdzenie liczby kanałów obrazu 
        img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR) # konwersja na BGR
    else:
        img = img_gray # jeśli ma 3 kanały to bez zmian

    results = _reader.readtext(img, detail=0, paragraph=True) # wywołanie OCR
    text = " ".join(results) # łączenie wyników 

    return text.strip() # zwraca wynik OCR
