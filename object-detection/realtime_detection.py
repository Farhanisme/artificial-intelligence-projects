import cv2
from ultralytics import YOLO

# Muat model YOLOv8 yang sudah Anda latih
# Pastikan file 'best.pt' berada di folder yang sama dengan script ini
model = YOLO('C:/.vscode/artificialintelligence/object-detection2/best.pt')
# model = YOLO('yolo')

# Mulai webcam
# Angka 0 berarti menggunakan webcam default. Ganti dengan path video jika ingin deteksi dari file.
cap = cv2.VideoCapture(0)

# Periksa apakah webcam berhasil dibuka
if not cap.isOpened():
    print("Error: Tidak bisa membuka kamera.")
    exit()

# Loop untuk membaca setiap frame dari webcam
while True:
    # Baca satu frame dari webcam
    ret, frame = cap.read()

    # Jika frame tidak berhasil dibaca, hentikan loop
    if not ret:
        print("Error: Tidak bisa menerima frame.")
        break

    # Lakukan deteksi objek pada frame
    # 'stream=True' direkomendasikan untuk video agar lebih efisien
    # results = model(frame, stream=True, conf=0.80)
    # results = model(frame, conf=0.75)
    results = model.predict(source=frame, stream=True, conf=0.87)


    # Proses hasil deteksi
    for r in results:
        # Dapatkan kotak pembatas (bounding box) dan label dari hasil
        # dan gambar ke dalam frame
        annotated_frame = r.plot()

        # Tampilkan frame yang sudah diberi anotasi (kotak dan label)
        cv2.imshow('YOLOv8 Deteksi Real-time', annotated_frame)

    # Hentikan loop jika tombol 'q' ditekan
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Lepaskan webcam dan tutup semua jendela OpenCV
cap.release()
cv2.destroyAllWindows()

print("Program dihentikan.")