

import subprocess # biblioteka do uruchamiania innych programów z poziomu Pythona.
                  # w tym przypadku do uruchamiania zewnętrznego programu labelImg.exe

import sys # biblioteka służąca do dostępku do informacji o bieżącej instancji Pythona
           # w tym przypadku do znalezienia ścieżki do interpretera Pythona - folder Scripts w venv

from pathlib import Path # do wygodnej pracy ze ścieżkami do plików
                         # w tym przypadku do zbudowania ścieżki ...\venv\Scripts\labelImg.exe

# instrukcja uruchomienia labelImg.exe
if __name__ == "__main__":

    # znajdowanoie katalogu Scripts 
    scripts_dir = Path(sys.executable).parent

    # tworzenie ścieżki do programu labelImg
    labelimg_path = scripts_dir / "labelImg.exe"

    # uruchomienie programu
    subprocess.run([str(labelimg_path)])
