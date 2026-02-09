
import csv # zaimportowanie modułu do obsługi plików .csv
from difflib import SequenceMatcher # zaimportowanie klasy do porównywania podobieństw tekstów

# funkcja do wczytania danych z pliku .csv
def load_room_data(csv_path="ocr_sala.csv"): # domyślnie bierze plik ocr_sala.csv
    data = [] # tworzy pustą listę na przechowywanie tekstu i numeru sali 
    with open(csv_path, "r", encoding="utf-8-sig") as f: # otwarcie pliku .csv w trybie odczytu 
        reader = csv.reader(f, delimiter=";") # tworzy czytnik CSV z separatorem ;
        for row in reader: # iteracja po wszytskich wierszach pliku 
            if len(row) >= 2: # sprawdza czy wiersz ma min 2 kolumny 
                data.append((row[0].strip(), row[1].strip())) # dodaje do listy krotkę row[0]-tekst, row[1]-sala
    return data # zwraca liste par (tekst, sala)

# funkcja do porównywania dwóch pojedynczych słów
def similarity(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() # zmienia słowa na małe litery, liczy współczynnik
                                                               # podobieństwa 

# funkcja do dzielenia tekstu na słowa 
def tokenize(text):
    words = [ # rozpoczęcie listy składanej - list comprehension
        w for w in text.replace(",", " ").replace(".", " ").split() # zmiana , i . na spacje 
    ]
    return words # zwraca listę przefiltrowanych słów

# funkcja do dopasowania odczytu OCR z wierszem CSV
def match_room(ocr_text, csv_path="ocr_sala.csv"):
    data = load_room_data(csv_path) # wczytanie danych z pliku 
    ocr_words = tokenize(ocr_text) # dzieli tekst z OCR na listę słów

    best_text = None # najlepsze dopasowanie tekstu 
    best_sala = None # najlepsze dopasowanie sali 
    best_score = -1 # wynik podobieństwa 

    # iteracja po wszytskich wierszach pliku csv
    for csv_text, csv_sala in data:
        csv_words = tokenize(csv_text) # podział tekstu csv na słowa 
        score = 0.0 # wynik dopasowania 

        # iteracja po każdym słowie OCR
        for ow in ocr_words:
            local_best = 0 # najlepsze dopasowanie danego słowa 
            for cw in csv_words: # porównanie jednego słowa OCR z wszytskimi z CSV
                s = similarity(ow, cw) # oblicza podobieństwo dwóch słów
                if s > local_best: # zapamiętuje najlepsze dopasowanie
                    local_best = s
            score += local_best # dodoaje najlepsze dopasowanie słowa do sumy 

        # normalizuje wynik niezależnie od liczby słów OCR
        score = score / max(1, len(ocr_words))

        # aktualizacja najlepszego dopasowania 
        if score > best_score:
            best_score = score
            best_text = csv_text
            best_sala = csv_sala

    # zwraca słownik z najlepiwj dopasowanym tekstem, numerem sali i wartością dopasowania  
    return {
        "text": best_text,
        "sala": best_sala,
        "score": best_score
    }
