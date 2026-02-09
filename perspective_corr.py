
import os # zaimportowanie modułu systemowego Pythona - łączenie ścieżek, sprawdzanie rozszerzeń
import math # zaimportowanie funkcji matematycznych - obliczanie kątów, długości linii
import cv2 # do konwwrsji barw, filtów, marfologii, znajdowania linii, zapisywania obrazów
import numpy as np # zaimportowanie modułu do operacji macierzowych - działania na punktach i liniach
from pathlib import Path

# funkcja do sprawdzania rozszerzenia, czyli czy plik to obraz - aby wiedzieć czy warto go pzretwarzać
def is_image(fn: str) -> bool:
    # rozdziela nazwę pliku od rozszerzenia
    # wybier rozszerzenie, np. .jpg
    # zmienie litery na małe, aby np. .JPG też działało
    # sprawdza czy rozszerzenie jest na liście obsługiwanych formatów
    return os.path.splitext(fn)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

# funkcja do zmniejszania obrazów do maksymalnego rozmiaru - szybsza detekcja krawędzi 
def downscale(img, max_side=1400):
    h, w = img.shape[:2] # pobranie wysokości i szerokości obrazu
    s = max(h, w) # najdłuższy bok obrazu
    if s <= max_side: # jeśli obraz jest mniejszy niż 1400 px po długim boku to nie jest skalowany
        return img, 1.0 # zwraca bez zmian 
    scale = max_side / s # oblicxenie ile razy trzeba zmniejszyć obraz - obliczenie skali
    # funkcja zwraca przeskalowany obraz i współczynnik skali - do przeliczenie potem lini do orginału
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA), scale

# funkcja do wydobycie najmocniejszych i najlepszych krawędzi, zmniejszenia szumu
def preprocess_edges(img_bgr: np.ndarray) -> np.ndarray: # przyjmowany jest obraz BGR i zwracany binarny z krawędziami
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) # RGB -> GRAY - Sobel i Canyy będą lepeij dziłać na skali
                                                     # szarości, pozwoli uniezależnić się od koloru drzwi/tabliczek

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) # wyrównanie histogramu, zwiększenie kontrastu
                                                                # 2.0 - zabezpieczy, żeby krawędzie nie były 
                                                                # przejaskrawione, 8x8 - każdy fragment obrazu 
                                                                # ma lokalnie poprawiony kontrast
    gray = clahe.apply(gray) # zwiększenie lokalnie kontrastu krawędzi - poprawi detekcję krawędzi w słabym świetle

    gray = cv2.GaussianBlur(gray, (9, 9), 0) # rozmycie Gaussa - usunie teksture drawna z drzwi, wygładzi
                                                         # szum, 9x9 - pozwoli wygładzić dobrze tło i krawędzie
                                                         # nadal są widoczne

    # filtr Sobela - pozwoli na rejestrację zmian krawędzi i jest odporny na szum
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) # zmiana pozioma - krawędzie pionowe
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) # zmiana pionowa - krawędzie poziome
    mag = cv2.magnitude(sx, sy) # obliczenie siły krawędzi
    thr = np.percentile(mag, 90) # wybór najlepszych krawędzi - górne 10% krawędzi (usunie teksture drzwi, odbicia światła)

    # filtr Canny'ego - wykryje wyraźne kontury, odrzuci szum
    edges = cv2.Canny(gray, 60, 180) # 60 - czule wykryje niewielkie gradienty,
                                     # 180 - pewnie wykryje silne krawędzie
    edges[mag < thr] = 0 # jesli krawędz nie jest wystarczjąco mocna to jest usuwana 

    # morfologia - łączy przerwy w liniach, usuwa małe dziury i pzrerwane krawędzie 
    kk = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)) # tworzy maskę 5x5
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kk, iterations=1) # dylatacja + erozja

    return edges # zwraca obraz binarny 


MIN_LEN_FRACS = [0.30, 0.25, 0.20, 0.15] # algorytm próbuje wykryć linie z różnymi progami długości od
                                         # najostrzejszych do mniej ostrych - dzięki temu działa na małych i
                                         # dużych tabliczkach, częściowo zasłoniętych
# funkcja do wykrywania prostych na obrazie krawędzi 
# filtrowanie według minimalnej długości i dopuszczalnej przerwy
def hough_lines(edges: np.ndarray, min_len_frac: float): # przyjmuje obraz krawędzi (wynik funkcji preprocess_edges)
                                                         # i liczbe określającą minimlaną długość lini jako procent 
                                                         # wielkości obrazu
    h, w = edges.shape[:2] # pobiera wysokość i szerokość obrazu krawędzi 
    min_dim = min(h, w) # bierze mniejszy z wymiarów obrazu - zapewni sensowną skalę 
    min_len = int(min_len_frac * min_dim) # oblicza minimalną długość linii 
    max_gap = int(0.03 * min_dim) # oblicza maksymalną dopuszczalną przerwę w linii - do 3% szerokości obrazu

    # transformacja Hougha
    lines = cv2.HoughLinesP(
        edges, 
        rho=1, # gęstość siatki 
        theta=np.pi / 180.0, # szukanie lini co 1 stopień - duża precyzja
        threshold=90, # minimalna liczba punktów na linii - suma pikseli krawedzi, 90 - słabe linie odpadają
        minLineLength=min_len, # odrzuca małe linie
        maxLineGap=max_gap # pozwala łączyć nieciągłe elementy w jedną linię 
    )
    return lines # zwraca listę wykrytych linii, każda linia w formacie [[x1, y1, x2, y2]]

# funkcja do sprawdzenia jaki procent punktów na danym odcinku leży na krawędzi - odrzucić można fałszywe linie
# funkcja przyjmuje obraz krawędzi, współrzędne punktów odcinka, i ile punktów sprawdzać wzdłóż linii - 60 
def support_ratio(edges, x1, y1, x2, y2, samples=60) -> float: 
    h, w = edges.shape[:2] # wymiary obrazu - punkty muszą mieścić się w granicach
    xs = np.linspace(x1, x2, samples) # tworzy 60 równomiernie rozłożonych punktów wzdłóż linii
    ys = np.linspace(y1, y2, samples)
    xs = np.clip(np.rint(xs).astype(int), 0, w - 1) # linie wykryte przez Hougha moga wychodzić poza krawędz
                                                    # obrazu, clip nie pozwala wyjść poza rozmiar obrazu
    ys = np.clip(np.rint(ys).astype(int), 0, h - 1)
    vals = edges[ys, xs] # pobiera wynik Canny'ego dla tych 60 punktów
    return float(np.count_nonzero(vals) / samples)

# funkcja do analizy wykrytych linii - co jest pionowe a co poziome 
def classify_and_filter(lines, edges):
    horizontals, verticals = [], [] # listy na linie pionowe i poziome 
    h, w = edges.shape[:2] # pobiera wysokość i szerokość obrazu  - do ustalenia środka linii

    # linie zwrócone sa w formacie [[x1, y1, x2, y2]] i teraz sa spłaszczane do listywspółrzędnych
    # pętle iteruje po każdej znalezionej linii
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx = x2 - x1 # obliczenie różnicy współrzędnych
        dy = y2 - y1
        length = float(math.hypot(dx, dy)) # oblicza długość odcinka = sqrt(dx^2 + dy^2)
        if length < 30: # jesli linia ma mniej niż 20 px to ją pomijamy 
            continue

        sup = support_ratio(edges, x1, y1, x2, y2, samples=60) # obliczenie ile % punktów z linii pokrywa się
                                                               # z krawędzią na obrazie 
        if sup < 0.40: # co najmniej 40% ma siępokrywac z prawdziwą krawędzią
            continue

        angle = math.degrees(math.atan2(dy, dx)) # obliczenie kąta linii w stopniach
        angle = (angle + 180.0) % 180.0 # zakres 0-180 stopni bo kierunek linii nie ma znaczenia 

        # odróżnianie linii pionowych od poziomych - mniejsza wartość oznacza bardziej pionową/poziomą klasę
        dist_h = min(angle, 180.0 - angle)  
        dist_v = abs(angle - 90.0) 

        # obliczanie środka linii - lokalizacja linii pomaga rozróżnić linie tabliczki (pionowe krawędzie są 
        # blisko prawej/lewej strony) i linie nieistotne (np. na środku tabliczki)
        midx = (x1 + x2) / 2.0
        midy = (y1 + y2) / 2.0

        # ocena "priorytetu" linii w obrazie
        # dla pionowych linii midx jest blisko lewej/prawej krawędzi, a edge_x jest małe, a dla poziomych midy
        # jest blisko góry/dołu a edge_y jest małe
        edge_x = min(midx, w - midx) / w
        edge_y = min(midy, h - midy) / h

        # obliczenie wag - preferencje linii
        # najbardziej pionowe linie są blisko boków, a najbardziej poziome blisko góra/ dół - większa waga
        w_vert = 1.0 + (0.5 - edge_x)
        w_horz = 1.0 + (0.5 - edge_y)

        # klasyfikacja linii - to co bliżej pionu to idzie do verticals, a co bliżej poziomu do horizontal
        # zapisywane są: współrzędne, długość, odchylenie od osi, support ratio, waga
        if dist_v < dist_h:
            verticals.append((x1, y1, x2, y2, length, dist_v, sup, w_vert))
        else:
            horizontals.append((x1, y1, x2, y2, length, dist_h, sup, w_horz))

    # sortowanie linii - wybór najlepszych
    # t[5] = dist_h lub dist_v - im mniejsze tym bardziej pozioma/pionowa linia
    # t[4] = długość  - im większa tym lepsza
    horizontals.sort(key=lambda t: (t[5], -t[4]))
    verticals.sort(key=lambda t: (t[5], -t[4]))

    return horizontals[:50], verticals[:50] # ograniczenie liczby linii - żeby nie analizować zbyt dużo linii


# funkcja do zmiany odcinka na równanie prostej - potrzebne do obliczenia punktu zbiegu
# dwa punkty -> iloczyn wektorowy -> współczynniki prostej
def seg_to_line(x1, y1, x2, y2): # przyjmuje współrzędne końców odcinka
    # stworzenie punktów jednorodnych aby operacje geometryczne dało się zapisać jako działanie macierzowe
    # każdy punkty to [x, y, 1] - potrzebny do transformacji projektowej 
    p1 = np.array([x1, y1, 1.0], dtype=float)
    p2 = np.array([x2, y2, 1.0], dtype=float)
    l = np.cross(p1, p2) # iloczyn wektorowy dwóch punktów w przestrzeni jednorodnej 
    n = math.hypot(l[0], l[1]) # obliczenie długości wektora sqrt(a^2 + b^2) - aby znormalizować równanie prostej 
    # jeśli długość nie jest zbliżona do 0 to można zrobić normalizację - SVD bedzie lepiej działać
    if n > 1e-9:
        l = l / n
    return l # zwraca równanie prostej jako wektor [a, b, c]

# funkcja do obliczenia zbiegu dla linii równoległych - potrzebne do obliczenia perspektywy
def estimate_vp_svd(segments):
    L = [] # lista do zapisania znormalizowanych równań linii
    # iteracja po przeystich liniach 
    for x1, y1, x2, y2, length, dist, sup, edge_w in segments:
        l = seg_to_line(x1, y1, x2, y2) # zmiana odcinka na prostą 
        w = (length * edge_w) # obliczenie wagi linii
        L.append(l * w) # równanie linii razy waga - dodoanie do macierzy 
    L = np.vstack(L) # tworzy macierz Nx3 - każdy wiersz to równanie jednej linii

    # SVD do znalezienia punktu zbiegu
    _, _, Vt = np.linalg.svd(L) # rozłożenie macierzy na L = U * E * V^T
    v = Vt[-1] # bierze ostatni wiersz - wektor v = [vx, vy, vz]

    # normalizacja - dzielenie przez współczynnik jednorodny, daje punkt w standardowej formie 2D
    if abs(v[2]) > 1e-9:
        v = v / v[2]

    # usunięcie złych linii
    res = np.abs(L @ v) # obliczenie jak bardzo linia nie przechodzi przez punkt zbiegu - im mniejsza wartość tym
                        # lepsze dopasowanie
    cut = np.percentile(res, 70) # zapewnia zostawienie 70% najlepszych linii, i odrzucenie 30% najgorszych
    L2 = L[res <= cut] # wybiera tylko te linie, które dobrze pasują do punktu zbiegu 
    if L2.shape[0] >= 2: # druga iteracja SVD wymaga min 2 linii
        _, _, Vt2 = np.linalg.svd(L2) # obliczenie punktu zbiegu - tylko z dobrych linii
        v2 = Vt2[-1]
        if abs(v2[2]) > 1e-9: # normalizacja punktu 
            v2 = v2 / v2[2]
        v = v2 # zastępuje punkt zbiegu ulepszona wersją 

    return v # zwraca finalny punkt zbiegu 

# funkcja do tworzenia 1 części homografii - usunięcie efektu perspektywy
def affine_rectification_H(vh, vv): # przyjmuje punkt zbiegu linii poziomych i pionowych 
    l_inf = np.cross(vh, vv) # obliczenie punktu nieskończoności - jesli 2 lnie maja byc równoległe do siebie to
                             # to ich punkt zbiegu będzie w nieskończoności 
    
    l_inf = l_inf / l_inf[2] # normalizacja równania prostej - 3 współczynnik prostej ma byc równy 1
    # tworzenie macierzy Ha (Affine Rectification) - macierz 3x3 gdzie 2 górne wiersze to identyczność - zachowują
    # położenie obrazu, a dolny wiersz to parametry linii nieskończoności - obraz bedzie przeskalowany 
    Ha = np.array([[1, 0, 0],
                   [0, 1, 0],
                   [l_inf[0], l_inf[1], 1]], dtype=float)
    return Ha

# funkcja do zastosowania transformacji perspektywicznej do listy punktów 
def apply_H(H, pts_xy):
    pts = np.asarray(pts_xy, dtype=float) # konwersja listy na tablicę NumpPy - łatwiej operować na macierzach 
    pts_h = np.hstack([pts, np.ones((len(pts), 1))]) # konwersja do współrzędnych jednorodnych 
    out = (H @ pts_h.T).T # transformacja - transponowanie Hpts_h aby zrobić H@(3xN), mnożenie macierzy razy
                          # kazdy punkt, transponowanie z powrotem wyniku
    out = out[:, :2] / out[:, 2:3] # zmiana z punktów jednoronych  na zwykłe współrzędne 2D
    return out # zwraca nową listę punktów po transformacji

# funkcja do obliczania uśrednionego kierunku/ wektora zbioru linii po homografii - określenie w którą strone idą
# linie aby jest potem ustawić pionowo lub poziomo 
def mean_direction_after_H(H, segments, want):
    vecs = [] # lista wektorów kierunku 
    ws = [] # lista wag 
    # iteracja po wszystkich liniach - pionowy i poziomych 
    for x1, y1, x2, y2, length, dist, sup, edge_w in segments:
        p = apply_H(H, [(x1, y1), (x2, y2)]) # transformacja obu końców linii homografią 
        dx, dy = (p[1] - p[0]).tolist() # wyznaczenie kierunku linii
        norm = math.hypot(dx, dy) # obliczenie długości wektora 
        if norm < 1e-8: # jeśli norma jest mniejsza od zera to uznajemy linie za złą i jest pomijana 
            continue
        ux, uy = dx / norm, dy / norm # normalizacja wektora 

        # stabilizacja kierunku - jeśli linie są np poziome to mogą mieć różne kierunki - jedna w lewo 
        # druga w prawo (średnia kierunku 0) - dlatego przy pozimych jest wymuszenie ux>0, a dla pionowych
        # uy>0, to pozwoli ustabilizować znak
        if want == 'h':
            if ux < 0:
                ux, uy = -ux, -uy
        else:
            if uy < 0:
                ux, uy = -ux, -uy

        # zapisanie wektora i wagi - dłuższy wektor ma większe znaczenie, a linie bliżej krawędzi obrazu
        # są uznawane za ważniejsze 
        vecs.append([ux, uy])
        ws.append(length * edge_w)

    # tworzenie macierzy z wektorów 
    vecs = np.array(vecs, dtype=float)
    ws = np.array(ws, dtype=float)
    m = (vecs * ws[:, None]).sum(axis=0) # obliczenie średniej ważonej wektorów - daje najważniejszy
                                         # wspólny kierunek
    n = float(np.linalg.norm(m)) # normalizacja - średnia długość wektora 
   
    return m / n # zwraca uśrednieny kierunek linii po rektyfikacji 

# funkcja do tworzenia macierzy Hm - do obracania i skalowania obrazu - linie mają być dokładnie pionowe 
# lub poziome
def axis_align_H(dh, dv): # przyjmuje średni kierunek linii poziomych i pionowych
    B = np.column_stack([dh, dv]) # tworzenie macierzy 2x2 (1 kolumna - poziom, 2 kolumna - pion) 
    M = np.linalg.inv(B) # tworzenie macierzy M = B^-1 - M ma zmienić kierunki na idealne osie 
    # wypełnienie macierzy homografii afinicznej (obrót + skalowanie) - górna część 2x2 M, ostatni wiersz 
    # [0 0 1] brak przesunięcia perspektywicznego 
    Hm = np.array([[M[0, 0], M[0, 1], 0],
                   [M[1, 0], M[1, 1], 0],
                   [0, 0, 1]], dtype=float)
    return Hm # Hm - druga część transformacji 

# funkcja do zastosoawania pełnej homografii dla całego obrazu - rzeczywiste wykrostowanie tabliczki 
def warp_keep_all(img, H): # przyjmuje obraz orginalny i macierz Hm @ Ha
    h, w = img.shape[:2] # pobranie wymiarów obrazu 
    # wyznaczenie nowego położenia narożników obrazu - lista 4 punktów 
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float)
    tc = apply_H(H, corners) # transformacja homografią 4 narożników 

    # obliczenie wymiarów obrazu po transformacji - min i max współrzędne wynikowego obrazu - bo po transformacji
    # obraz może się przesunąć, porzerzyc
    minx, miny = tc.min(axis=0)
    maxx, maxy = tc.max(axis=0)

    # obliczenie przesunięcia - używanie dodatnich współrzędnych - jeśli narożnik ma ujemne współrzędne to
    # daje przesunięcie aby był w (0, 0)
    tx = -minx if minx < 0 else 0
    ty = -miny if miny < 0 else 0

    # tworzenie macierzy przesunięcia - dodoanie tx/ty do współrzędnych x/y
    T = np.array([[1, 0, tx],
                  [0, 1, ty],
                  [0, 0, 1]], dtype=float)
    H2 = T @ H # najpierw prostowanie (H), potem przesunięcie (T)

    # obliczenie nowychwymiarów obrazu (zaokrąglenie w górę, żeby obraz się zmieścił)
    out_w = int(math.ceil(maxx - minx))
    out_h = int(math.ceil(maxy - miny))

    # transformowanie obrazu 
    out = cv2.warpPerspective( # pełna homografia dla każdego piksela
        img, H2, (out_w, out_h),
        flags=cv2.INTER_CUBIC, # dobra jakościowo interpolacja 
        borderMode=cv2.BORDER_REPLICATE # powtórzenie pikseli na krawędziach aby nie robić czarnej ramki 
    )
    return out # zwraca wyprostowaną tabliczke 

# funkcja do zastosowania algorytmu 
def compute_homography_from_lines(img_bgr): # przyjmuje obraz w skali BGR
    small, scale = downscale(img_bgr, 1400) # zmniejsza obraz do max 1400px, zapisuje skale - szybsze
                                            # wykrycie linii, mniej szumu 
    edges = preprocess_edges(small) # wykrycie krawędzi - ostrzejsze krawędzie, bez szumu 

    # pętla po różnychprogach minimalnej długości linii - tabliczka czasem niepełna, krzywa - pozwala
    # pominąć krótsze linie
    for min_len_frac in MIN_LEN_FRACS:
        lines = hough_lines(edges, min_len_frac=min_len_frac) # wykrywanie linii 
        h_small, v_small = classify_and_filter(lines, edges) # klasyfikacja linii 

        # przelioczenie linii na skalę orginału - wykrywanie linii było na zmniejszonym obrazie
        def up(seg):
            x1, y1, x2, y2, length, dist, sup, ew = seg
            return (x1 / scale, y1 / scale, x2 / scale, y2 / scale, length / scale, dist, sup, ew)

        # tworzenie listy przeskalowanych linii  
        h = [up(s) for s in h_small]
        v = [up(s) for s in v_small]

        # obliczenie punktów zbiegu 
        vh = estimate_vp_svd(h)
        vv = estimate_vp_svd(v)
       
        Ha = affine_rectification_H(vh, vv) # obliczenie homografii afinicznej 

        # wykrycie średnich kierunków po rektyfikacji - jak obraz się obróci aby linie były pionowe/poziome
        dh = mean_direction_after_H(Ha, h, want='h')
        dv = mean_direction_after_H(Ha, v, want='v')
       
        Hm = axis_align_H(dh, dv) # obliczenie homografii osiowej - tabliczka prostopadła do osi obrazu 
        H = Hm @ Ha # całkowita transformacja - usunięcie perspektywy + ustawienie osi 

        # zapisanie stanu jako najlepszy - niepotrzebne dalsze próby 
        best = (H, h, v, edges, small, scale, min_len_frac)
        break

    H, h, v, edges, small, scale, min_len_frac = best # przygotowanie danych debugowych
    return H, {
        "reason": "ok",
        "h_count": len(h),
        "v_count": len(v),
        "min_len_frac": min_len_frac,
        "edges_small": edges,
        "small": small,
        "scale": scale,
        "h_small": [(s[0], s[1], s[2], s[3]) for s in classify_and_filter(hough_lines(edges, min_len_frac), edges)[0]],
        "v_small": [(s[0], s[1], s[2], s[3]) for s in classify_and_filter(hough_lines(edges, min_len_frac), edges)[1]],
    }

# funkcja do zastosowania algorytmu na 1 zdjęciu - dowizalizacji działania programu 
def rectify_single_image(img_bgr): # przyjmuje obraz orginalny 
    H, dbg = compute_homography_from_lines(img_bgr) # wywołuje poprzednia funkcję całego algorytmu 
    # jeśli nie uda się policzyć homografii zwróci orginał 
    if H is None: 
        return img_bgr
    rect = warp_keep_all(img_bgr, H) # jeśli H jest ok to stosuje do obrazu 
    # jeśli transformacja rozwali obraz na duży obszar  to zwróci orginał 
    if rect is None:
        return img_bgr
    return rect # zwraca wyprostowany obszar 

# funkcja do zastosowania algorytmu na folderze zdjęć - do testów czy to działa
def rectify_folder(input_dir, output_dir): # przyjmuje folder wejściowy i wyjściowy 
    # konwersja ścieżek do obiektów Path aby łatwiej pracować na plikach 
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True) # tworzy folder wyjściowy jeśli taki nie  istanieje 
    # lista obrazów do pzretworzenia 
    files = [f for f in input_dir.iterdir() if f.suffix.lower() in [".jpg", ".png", ".bmp"]]
    # pętla przetwarzania każdego obrazu 
    for file in files:
        print(f"[INFO] Przetwarzanie: {file.name}") # wyświetla nazwe obecnie przetwarzanego zdjęcia 
        img = cv2.imread(str(file)) # wczytuje obraz 

        result = rectify_single_image(img) # korekcja perspektywy 
        save_path = output_dir / file.name # ścieżka do zapisu plików 
        cv2.imwrite(str(save_path), result) # zapis obrazu 

# uruchomi funkcję rectify_folder gdy plik będzie ustawiony jako stratowy 
if __name__ == "__main__":
    input_folder = "cropped_signs/predict/crops/tabliczka" # folder wejściowy 
    output_folder = "perspective_correction" # folder do zapisu wyników 
    rectify_folder(input_folder, output_folder) # uruchomienie procesu 







