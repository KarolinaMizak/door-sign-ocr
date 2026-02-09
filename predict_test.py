

from ultralytics import YOLO # zaimportowanie klasy YOLO z biblioteki Ultralytics
                             # pozwala załadować model i wykonać detekcję


from pathlib import Path # ułatwi pracę ze ścieżkami do plików

# wczytanie wytrenowanego modelu 
model = YOLO("models/best.pt")

# funckja do detekcji tabliczki i jej wycięcia
def detect_sign(image_path):

    # wywołanie predykcji YOLO
    results = model.predict(
        source=image_path, # YOLO dostaje obraz na którym ma wykryć tabliczkę
        save=True, # zapisuje obraz z wrysowaną ramką
        save_crop=True, # zapisuje wycięte tabliczki 
        conf=0.8, # pewność moddelu 80%
        project="runs/detect", #folder do zapisu wyników
        name="predict", #podfolder projektu - tu będą zapisane wyniki
        exist_ok=True # aby nie tworzyć nowego folderu "predict" przy każdym uruchomieniu programu - jeden będzie
                      # nadpisywany przy każdym uruchomieniu
    )

    save_dir = Path(results[0].save_dir) # pobranie ścieżki do folderu gdzie zapisane zostały wyniki

    image_name = Path(image_path).name # pobranie nazwy wejściowego obrazu
    detected_image_path = save_dir / image_name # obraz z detekcją pod ta samą nazwą 

    crops_dir = save_dir / "crops" # tworzenie ścieżki do folderu gdzie sa wycięte tabliczki
    crop_path = None # początkowo niewiadomo czy crop istnieje więc tworzone jest miejsce na niego później

    # sprawdzenie czy utworzony został folder "crops" 
    if crops_dir.exists():
        crop_candidates = list(crops_dir.rglob(image_name)) # przeszukanie folderu w poszukiwaniu pliku o nazwie
                                                            # image_name
        # sprawdzenie czy lista nie jest pusta
        if crop_candidates:
            crop_path = crop_candidates[0]  # jeśli wycięcie zostało zapisane to brana jest pierwsza ścieżka z listy 

    return str(detected_image_path), str(crop_path) if crop_path else None

