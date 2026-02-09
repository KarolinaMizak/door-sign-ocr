
from ultralytics import YOLO # zaimportowanie klasy YOLO z bibliotek Ultralytics
                             # pozwala tworzyć, trenować i używać modelu YOLO

# utworzenie obiektu modelu, który wczytuje istniejące wagi
model = YOLO("yolov8n.pt")

# wywołanie funkcji treningu modelu
model.train(
    data="dataset.yaml", # z tego pliku model bierze dane do treningu (plik zawiera ścieżki do folderów ze
                         # zdjęciami i etykietami)
    epochs=50, # liczba epok treningu (50 to bezpieczna wartość i bardzo często używana)
    imgsz=640 # wielkość wejściowych obrazów 640x640 (standardowa wartość zapewniająca jednocześnie jakość
              # detekcji i szybkość treningu)
    )

print("\nGOTOWE!")

