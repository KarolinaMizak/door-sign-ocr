# 📷 Czytnik tabliczek / numerów sal (OpenCV + OCR)

Aplikacja w Pythonie, która automatycznie odczytuje tekst z tabliczki na drzwiach ze zdjęcia wykonanego na korytarzu uczelni. 
Program wykonuje wstępne przetwarzanie obrazu (m.in. poprawa perspektywy) i uruchamia OCR, aby zwrócić wynik jako tekst.

## ✨ Funkcje
- Wczytanie zdjęcia korytarza zawierającego drzwi
- Detekcja tabliczki za pomocą modelu YOLO oraz wycięcie tabliczki ze zdjęcia 
- Detekcja krawędzi i **korekcja perspektywy** (prostowanie tabliczki)
- Poprawa czytelności: filtracja / kontrast / binaryzacja
- OCR (odczyt tekstu) i zapis wyniku
- Porównanie odczytanego tekstu z plikiem CSV zawierającym poprawny tekst znajdujący się na tabliczce


## 🧰 Technologie
- Python
- OpenCV
- Tkinter
- NumPy
- YOLO
- EasyOCR


