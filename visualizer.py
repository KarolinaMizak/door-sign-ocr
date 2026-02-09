import os # do usuwania pliku tymczasowego 
import tkinter as tk # do budowy graficznego interfejsu użytkownika 
from tkinter import filedialog, messagebox # do okna wyboru pliku i okna informacyjnego 
from PIL import Image, ImageTk, ImageOps # do wczytania obrazu, wyświetlenia w Tkinterze i operacji pomocniczych 
import cv2 # do wczytania, zapisu i konwersji barw
from predict_test import detect_sign # do detekcji tabliczki YOLO
from perspective_corr import rectify_single_image # do korekcji perspektywy tabliczki 
from prepare_for_ocr import prepare_for_ocr # do przygotowania pod odczyt OCR
from run_easyocr import ocr_single_image # do wywołania OCR
from match_room import match_room # do dopasowania sali i porównanaia csv z ocr

# do pokazania okna informacyjnego - że trwa przetwarzania obrazu i trzeba chwile poczekać 
def show_processing_window(parent):
    win = tk.Toplevel(parent) # tworzy okno nadrzędne względem głównego okna 
    win.title("Przetwarzanie obrazu") # tytuł okna 
    win.geometry("350x100") # wymiary tego okna 
    win.resizable(False, False) # blokuje możliwość zmiany rozmiaru okna 

    label = tk.Label( # tworzenie etykiety z komunikatem dla użytkownika 
        win,
        text="Trwa przetwarzanie \nProszę czekać", # tekst w oknie
        font=("Arial", 12) # rozmiar i czcionka tesktu 
    )
    label.pack(expand=True, pady=20) # wyśrodkowanie tekstu w oknie 

    win.update() # wymusza natychmiastowe wyświetlenie okna 
    return win

# funkcja do poprawy orientacji obrazu 
def fix_orientation(img):
    try:
        img = ImageOps.exif_transpose(img) # obraca obraz zgodnie z danymi EXIF
    except Exception:
        pass
    return img # ignoruje błędy żeby program sie nie zatrzymał 

# funkcja do wczytania obrazu i wyświetleniu go w GUI
def load_image_to_label(path, label, max_width, max_height):
    img = Image.open(path) # wczytuje obraz z dysku 
    img = fix_orientation(img) # poprawia orientacje - żeby obraz wczytany nie był np. poziomo 
    img.thumbnail((max_width, max_height)) # skaluje obraz aby zmieścił się w interfejsie 
    img_tk = ImageTk.PhotoImage(img) # konwertuje obraz do formatu Tkinter
    label.configure(image=img_tk) # wyświetla obraz i zabezpiecza przed usunięciem z pamięci 
    label.image = img_tk

# funkcja do sterowania całym pipeline przetwarzania 
def choose_image(initial=False):
    file_path = filedialog.askopenfilename( # wyświetla okno wyboru obrazu 
        initialdir="dataset/test/images",
        title="Wybierz zdjęcie do analizy",
        filetypes=[("Obrazy JPG", "*.jpg"), ("Obrazy PNG", "*.png"), ("Wszystkie pliki", "*.*")]
    )
    # sprawdzenie czy użytkownik wybrał plik 
    if not file_path:
        if initial:
            messagebox.showinfo("Info", "Nie wybrano obrazu. Program zostanie zamknięty.")
            root.destroy()
        return # jeśli użytkownik wybierze obraz to start programu, jeśli nie to zamyka program 
    processing_win = show_processing_window(root) # wyświetla okno, że obraz jest przetwarzany 


    # wyświetla orginalne zdjęcie w punkcie 1
    load_image_to_label(
        file_path,
        img_original,
        max_width=window_width // 3,
        max_height=window_height // 3
    )

    # uruchamia detekcję tabliczki i zapisuje ścieżki do wyników
    detected_path, crop_path = detect_sign(file_path)

    # sprawdzenie czy detekcja się powiodła 
    if detected_path:
        load_image_to_label( # wyświetla obraz z zaznaczona tabliczka w punkcie 2. 
            detected_path,
            img_detection,
            max_width=window_width // 3,
            max_height=window_height // 3
        )

    # sparwdza czy udało się wyciąć tabliczkę 
    if crop_path:
        load_image_to_label(
            crop_path,
            img_crop,
            max_width=window_width // 3,
            max_height=window_height // 3
        )

        # wczytuje obraz tabliczki do formatu OpenCV
        crop_cv = cv2.imread(crop_path)
        persp = rectify_single_image(crop_cv) # wykonuje korekcje perspektywy 

        temp_persp = "temp_persp.jpg" # tworzy plik tymczasowy
        cv2.imwrite(temp_persp, persp) # zapisuje obraz po konwersji do pliku tymczasowego 

        load_image_to_label( # wyświetla obraz po korekcji perspektywy
            temp_persp,
            img_perspective,
            max_width=window_width // 3,
            max_height=window_height // 3
        )
        os.remove(temp_persp) # usuwa plik tymczasowy 

        ocr_img = prepare_for_ocr(persp) # przygotowanie obrazu pod OCR
        ocr_img_bgr = cv2.cvtColor(ocr_img, cv2.COLOR_GRAY2BGR) # konwersja na 3 kanały do wyświetlania 

        temp_preocr = "temp_preocr.png" # tworzy plik tymczasowy 
        cv2.imwrite(temp_preocr, ocr_img_bgr) # zapisuje obraz do pliku tymczasowego po przetworzeniu 

        load_image_to_label( # wykonuje odczyt tekstu z obrazu
            temp_preocr,
            img_preproc,
            max_width=window_width // 3,
            max_height=window_height // 3
        )
        os.remove(temp_preocr) # usuwa plik tymczasowy 

       
        try:
            ocr_text = ocr_single_image(ocr_img) # odczyt tekstu OCR
        except Exception as e:
            ocr_text = f"[Błąd OCR: {e}]"

        img_ocr.config( # wyświetla czysty odczyt OCR
            text=ocr_text,
            fg="black",
            font=("Arial", 12),
            justify="left",
            wraplength=window_width // 4
        )

        # dopasowanie tekstu ocr do danych z pliku csv
        result = match_room(ocr_text, "ocr_sala.csv")

        if result and result["text"]:
            matched_text = result["text"]
            img_ocr_fixed.config( # wyświetla poprawiony tekst 
                text=matched_text,
                fg="black",
                font=("Arial", 12),
                justify="left",
                wraplength=window_width // 4
                
            )
        else:
            img_ocr_fixed.config( 
                text="Brak dopasowania",
                fg="gray",
                font=("Arial", 12)
            )

        # wyświetla numer dopasowanej sali i poziom dopasowania tekstu 
        if result and result["sala"]:
            room_display = (
                f"Sala: {result['sala']}\n"
                f"Dopasowanie: {result['score']:.2f}"
            )
        else:
            room_display = "Brak dopasowania"

        img_room.config(
            text=room_display,
            fg="black",
            font=("Arial", 12),
            justify="left",
            wraplength=window_width // 4
        )
        processing_win.destroy() # zamyka okno przetwarzania obrazu 

   
    else:
        img_crop.config(text="Brak cropa", fg="gray")
        img_perspective.config(text="Brak korekcji", fg="gray")
        img_preproc.config(text="Brak preprocessing OCR", fg="gray")
        img_ocr.config(text="Brak OCR", fg="gray")
        img_ocr_fixed.config(text="Brak dopasowania", fg="gray")

# wymiary okna interfejsu
window_width = 1600
window_height = 900

root = tk.Tk() # twozry okno interfejsu 
root.title("Wizualizacja przetwarzania tabliczki") 
root.geometry(f"{window_width}x{window_height}")

grid = tk.Frame(root)
grid.pack(fill="both", expand=True, pady=10)

# 4 kolumny dla obu rzędów 
for c in range(4):
    grid.columnconfigure(c, weight=1)

# wysokość rzędów - 50% góra, 50% dół
grid.rowconfigure(0, weight=1) # podpisy 1-4
grid.rowconfigure(1, weight=3) # zdjęcia 1–4
grid.rowconfigure(2, weight=1) # podpisy 5–8
grid.rowconfigure(3, weight=3) # zdjęcia 5–8


# podpisy 1-4 (góra interfejsu)
lbl1 = tk.Label(grid, text="1. Oryginalne zdjęcie", font=("Arial", 14))
lbl1.grid(row=0, column=0, pady=5)

lbl2 = tk.Label(grid, text="2. Detekcja tabliczki", font=("Arial", 14))
lbl2.grid(row=0, column=1, pady=5)

lbl3 = tk.Label(grid, text="3. Wycięcie tabliczki", font=("Arial", 14))
lbl3.grid(row=0, column=2, pady=5)

lbl4 = tk.Label(grid, text="4. Korekcja perspektywy", font=("Arial", 14))
lbl4.grid(row=0, column=3, pady=5)


# zdjęcia 1-4
img_original = tk.Label(grid)
img_original.grid(row=1, column=0, pady=10)

img_detection = tk.Label(grid)
img_detection.grid(row=1, column=1, pady=10)

img_crop = tk.Label(grid)
img_crop.grid(row=1, column=2, pady=10)

img_perspective = tk.Label(grid)
img_perspective.grid(row=1, column=3, pady=10)


# podpisy 5-8 (dół interfejsu)
lbl5 = tk.Label(grid, text="5. Korekcja pod odczyt tekstu", font=("Arial", 14))
lbl5.grid(row=2, column=0, pady=5)

lbl6 = tk.Label(grid, text="6. Odczyt tekstu", font=("Arial", 14))
lbl6.grid(row=2, column=1, pady=5)

lbl7 = tk.Label(grid, text="7. Poprawa odczytu", font=("Arial", 14))
lbl7.grid(row=2, column=2, pady=5)

lbl8 = tk.Label(grid, text="8. Dopasowanie sali", font=("Arial", 14))
lbl8.grid(row=2, column=3, pady=5)


# zdjęcia/ teksty 5-8
img_preproc = tk.Label(grid)
img_preproc.grid(row=3, column=0, pady=10)

img_ocr = tk.Label(grid)
img_ocr.grid(row=3, column=1, pady=10)

img_ocr_fixed = tk.Label(grid)
img_ocr_fixed.grid(row=3, column=2, pady=10)

img_room = tk.Label(grid)
img_room.grid(row=3, column=3, pady=10)

# okno wyboru zdjęcia 
btn = tk.Button(root, text="Wybierz zdjęcie", command=choose_image, height=2, width=20)
btn.pack(pady=20)

root.after(300, lambda: choose_image(initial=True))
root.mainloop()
