import cv2
import mediapipe as mp
import math

# Inisialisasi MediaPipe Face Detection dan Face Mesh
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

# Inisialisasi webcam
cap = cv2.VideoCapture(0)

# Ambang batas usia untuk diklasifikasikan sebagai lansia
AMBANG_BATAS_LANSIA = 60

# Fungsi untuk estimasi usia (ini adalah model yang sangat sederhana)
# Untuk hasil yang lebih akurat, diperlukan model machine learning yang lebih kompleks.
def estimasi_usia(face_landmarks, width, height):
    """
    Fungsi sederhana untuk mengestimasi usia berdasarkan rasio fitur wajah.
    CATATAN: Ini adalah penyederhanaan dan bukan metode yang akurat secara ilmiah.
    """
    try:
        # Mengambil beberapa titik landmark kunci untuk estimasi
        # Contoh: jarak antara mata, hidung, dan dagu
        p1 = face_landmarks.landmark[4]  # Ujung hidung
        p2 = face_landmarks.landmark[152] # Dagu
        p3 = face_landmarks.landmark[234] # Sudut mata kanan
        p4 = face_landmarks.landmark[454] # Sudut mata kiri

        # Menghitung jarak vertikal (dagu ke hidung)
        jarak_vertikal = math.sqrt(((p1.x - p2.x) * width)**2 + ((p1.y - p2.y) * height)**2)

        # Menghitung jarak horizontal (antar mata)
        jarak_horizontal = math.sqrt(((p3.x - p4.x) * width)**2 + ((p3.y - p4.y) * height)**2)

        if jarak_horizontal == 0:
            return 30 # Nilai default jika jarak 0 untuk menghindari error

        # Rasio sederhana sebagai dasar estimasi
        rasio = jarak_vertikal / jarak_horizontal
        
        # Formula regresi linear sederhana (contoh, perlu disesuaikan)
        # Angka-angka ini (35, 15) adalah hasil kalibrasi kasar
        estimasi = int(35 * rasio - 15)

        return max(18, min(80, estimasi)) # Batasi hasil estimasi antara 18 dan 80 tahun

    except:
        return 30 # Nilai default jika terjadi error

# Memulai loop deteksi dengan Face Mesh untuk mendapatkan landmark
with mp_face_mesh.FaceMesh(
    max_num_faces=5,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as face_mesh:

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Gagal mengakses kamera.")
            break

        # Konversi warna BGR ke RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Proses gambar untuk deteksi wajah
        results = face_mesh.process(image_rgb)
        
        # Mendapatkan dimensi gambar
        height, width, _ = image.shape

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Menggambar landmark pada wajah (opsional)
                # mp_drawing.draw_landmarks(
                #     image=image,
                #     landmark_list=face_landmarks,
                #     connections=mp_face_mesh.FACEMESH_TESSELATION,
                #     landmark_drawing_spec=None,
                #     connection_drawing_spec=mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1))

                # Mendapatkan kotak pembatas (bounding box) dari landmark
                x_min = width
                y_min = height
                x_max = 0
                y_max = 0
                for landmark in face_landmarks.landmark:
                    x, y = int(landmark.x * width), int(landmark.y * height)
                    if x < x_min:
                        x_min = x
                    if y < y_min:
                        y_min = y
                    if x > x_max:
                        x_max = x
                    if y > y_max:
                        y_max = y

                # Menggambar kotak di sekitar wajah
                cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
                
                # Estimasi usia
                usia = estimasi_usia(face_landmarks, width, height)
                
                # Tentukan label berdasarkan usia
                if usia > AMBANG_BATAS_LANSIA:
                    label = f"Lansia (Usia: {usia})"
                    warna_text = (0, 0, 255) # Merah untuk lansia
                else:
                    label = f"Dewasa (Usia: {usia})"
                    warna_text = (0, 255, 0) # Hijau untuk non-lansia
                
                # Menampilkan label usia di atas kotak
                cv2.putText(image, label, (x_min, y_min - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, warna_text, 2)

        # Menampilkan hasil
        cv2.imshow('Deteksi Wajah dan Estimasi Usia Lansia', image)

        # Tombol keluar (tekan 'q')
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

# Melepaskan webcam dan menutup semua jendela
cap.release()
cv2.destroyAllWindows()