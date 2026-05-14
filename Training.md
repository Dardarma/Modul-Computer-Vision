# PROSES TRAINING, EVALUASI, IMPLEMENTASI, DAN PENGHITUNGAN OBJEK

## 1. Persiapan Environment

Sebelum masuk ke proses training model YOLO, hal pertama yang perlu dipastikan adalah environment yang digunakan sudah sesuai. Hal ini penting karena proses training computer vision cukup berat dan sangat bergantung pada kecocokan software dengan hardware, terutama GPU dan CUDA.

Jika versi software seperti PyTorch, CUDA, dan driver NVIDIA tidak cocok, biasanya akan muncul masalah seperti:
- GPU tidak terdeteksi,
- training berjalan sangat lambat,
- error CUDA,
- atau bahkan training gagal dijalankan.

Karena itu, sebelum training dilakukan pengecekan terlebih dahulu untuk memastikan GPU dapat digunakan dengan baik.

---

### A. Mengecek PyTorch dan CUDA

Berikut adalah kode sederhana untuk mengecek apakah PyTorch berhasil mendeteksi GPU dan CUDA.

```python
import torch

print("Torch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("Available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
```

Penjelasan:
- `torch.__version__` → untuk melihat versi PyTorch yang digunakan
- `torch.version.cuda` → untuk melihat versi CUDA yang digunakan PyTorch
- `torch.cuda.is_available()` → mengecek apakah CUDA aktif dan GPU bisa digunakan
- `torch.cuda.get_device_name(0)` → menampilkan nama GPU yang terdeteksi

Jika bagian `Available` menghasilkan `True`, berarti GPU sudah berhasil dikenali dan dapat digunakan untuk training model.

Contoh output:

```python
Torch: 2.12.0+cu126
CUDA: 12.6
Available: True
GPU: NVIDIA GeForce RTX 5050 Laptop GPU
```

Output tersebut menunjukkan bahwa:
- PyTorch berhasil terinstall,
- CUDA berhasil terbaca,
- dan GPU NVIDIA sudah siap digunakan untuk training.

---

### B. Mengecek GPU Menggunakan NVIDIA-SMI

Selain menggunakan PyTorch, pengecekan GPU juga dapat dilakukan menggunakan perintah:

```bash
nvidia-smi
```

Perintah ini digunakan untuk melihat informasi GPU NVIDIA secara langsung, seperti:
- nama GPU,
- versi driver,
- penggunaan VRAM,
- temperatur GPU,
- dan proses yang sedang berjalan.

Contoh hasil `nvidia-smi`:

```bash
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 576.xx              Driver Version: 576.xx         CUDA Version: 12.9       |
+-----------------------------------------------------------------------------------------+
| GPU  Name                     Memory-Usage                                              |
| 0    NVIDIA GeForce RTX ...  1200MiB / 8192MiB                                         |
+-----------------------------------------------------------------------------------------+
```

Dari hasil tersebut dapat diketahui apakah GPU sedang digunakan dan apakah VRAM masih cukup untuk proses training.

---

### C. Debug Jika GPU Tidak Terdeteksi

Jika GPU tidak terdeteksi atau `torch.cuda.is_available()` menghasilkan `False`, beberapa hal yang perlu dicek adalah:

- driver NVIDIA sudah terinstall,
- CUDA sudah sesuai dengan versi PyTorch,
- menggunakan versi PyTorch CUDA, bukan CPU only,
- dan memastikan GPU memang terdeteksi oleh sistem.

Biasanya masalah paling umum terjadi karena:
- versi CUDA tidak cocok,
- driver terlalu lama,
- atau salah install PyTorch.

Karena itu, pengecekan environment sebelum training sangat penting agar proses training berjalan lancar dan tidak mengalami error di tengah jalan.


## 2. Training Model YOLOv8

Setelah environment siap dan GPU berhasil terdeteksi, langkah berikutnya adalah melakukan proses training model YOLOv8.

Training adalah proses dimana model belajar mengenali objek berdasarkan dataset yang sudah dibuat sebelumnya. Pada project ini, model dilatih untuk mendeteksi kendaraan dari dataset CCTV yang telah dianotasi menggunakan Roboflow.

Dataset yang digunakan dapat diakses melalui link berikut:

```text
https://drive.google.com/file/d/11mrnMiekdQFDVY8-Hsjjdl22kV1xvHr_/view?usp=drive_link
```

---

### a. Konfigurasi Training

Sebelum training dimulai, beberapa parameter perlu ditentukan terlebih dahulu, seperti:
- lokasi dataset,
- model YOLO yang digunakan,
- jumlah epoch,
- ukuran gambar,
- batch size,
- dan lokasi penyimpanan hasil training.

Pada project ini digunakan model:
- `yolov8m.pt`

Model ini merupakan versi medium dari YOLOv8 yang memiliki performa cukup baik untuk deteksi objek dengan tetap mempertimbangkan penggunaan VRAM.

---

### b. Kode Training

Berikut adalah kode yang digunakan untuk proses training:

```python
from ultralytics import YOLO
import shutil
from pathlib import Path

# Configuration
CONFIG = {
    "data": "C:/public/kuliah/D4/smt 8/Computer vision/tugas_detction/Dataset CCTV/data.yaml",
    "model": "yolov8m.pt",
    "epochs": 150,
    "imgsz": 960,
    "batch": 8,
    "device": 0,
    "project": "runs/traffic",
    "name": "v2"
}

def train():
    """Run training with configured parameters"""
    print("🚀 Starting YOLOv8 Training")
    print(f"   Dataset: {CONFIG['data']}")
    print(f"   Model: {CONFIG['model']}")
    print(f"   Epochs: {CONFIG['epochs']}")
    
    # Load model
    model = YOLO(CONFIG["model"])
    
    # Train
    results = model.train(
        data=CONFIG["data"],
        epochs=CONFIG["epochs"],
        imgsz=CONFIG["imgsz"],
        batch=CONFIG["batch"],
        device=CONFIG["device"],
        project=CONFIG["project"],
        name=CONFIG["name"],
        patience=50,
        verbose=True,
        cos_lr=True,
        cache=True,
        mosaic=1.0,
        mixup=0.2,
        exist_ok=True
    )
    
    # Copy best model to models/
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    output_path = Path("models") / f"traffic_{CONFIG['name']}.pt"
    output_path.parent.mkdir(exist_ok=True)
    shutil.copy(best_pt, output_path)
    
    print(f"\n✅ Training complete!")
    print(f"   Best model saved to: {output_path}")
    print(f"   mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.3f}")
    
    return results

if __name__ == "__main__":
    train()
```

---

### c. Penjelasan Singkat Parameter Training

Beberapa parameter penting pada training:

| Parameter | Fungsi |
|---|---|
| `data` | Lokasi file `data.yaml` dataset |
| `model` | Model awal YOLO yang digunakan |
| `epochs` | Jumlah pengulangan training |
| `imgsz` | Ukuran gambar input |
| `batch` | Jumlah gambar per proses training |
| `device` | GPU yang digunakan |
| `cache=True` | Mempercepat loading dataset |
| `mosaic` | Augmentasi gabungan beberapa gambar |
| `mixup` | Menggabungkan dua gambar untuk augmentasi |

Pada training ini digunakan:
- `150 epoch`
- ukuran gambar `960`
- dan batch size `8`

Semakin besar ukuran gambar biasanya detail objek menjadi lebih baik, tetapi penggunaan VRAM juga semakin besar.

---

### d. Proses Training

Saat program dijalankan, YOLO akan:
1. membaca dataset dari file `data.yaml`,
2. memuat model YOLOv8,
3. melakukan training per epoch,
4. menghitung loss dan akurasi,
5. lalu menyimpan model terbaik secara otomatis.

Selama training berjalan, terminal akan menampilkan informasi seperti:
- progress epoch,
- GPU usage,
- box loss,
- classification loss,
- dan nilai mAP.

---

### e. Output yang Diharapkan

Jika training berhasil, maka akan muncul output seperti:

```python
🚀 Starting YOLOv8 Training
Dataset: Dataset CCTV/data.yaml
Model: yolov8m.pt
Epochs: 150
```

Selama training:

```python
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss
1/150      6.5G      1.24       0.98       1.11
2/150      6.5G      1.10       0.85       1.02
...
```

Setelah selesai:

```python
✅ Training complete!
Best model saved to: models/traffic_v2.pt
mAP50: 0.921
```

---

### f. Hasil Training

Setelah proses training selesai, YOLO akan menghasilkan beberapa file penting seperti:
- `best.pt` → model terbaik hasil training
- `last.pt` → model pada epoch terakhir
- grafik hasil training
- confusion matrix
- dan hasil evaluasi model

Model terbaik nantinya akan digunakan untuk proses:
- evaluasi,
- implementasi deteksi,
- dan penghitungan objek kendaraan.


## 3. Evaluasi Model

Setelah proses training selesai, langkah berikutnya adalah melakukan evaluasi model. Evaluasi dilakukan untuk mengetahui seberapa baik model YOLO dalam mendeteksi objek kendaraan pada dataset yang digunakan.

Pada tahap ini dilakukan beberapa jenis evaluasi seperti:
- pengukuran performa model menggunakan metrics,
- visualisasi hasil prediksi,
- serta perbandingan antara ground truth dan hasil prediksi model.

---

### a. Evaluasi Metrics Model

Evaluasi pertama dilakukan menggunakan fitur validasi bawaan dari YOLOv8.

Berikut kode yang digunakan:

```python
from ultralytics import YOLO

# Load model terbaik
model = YOLO("C:/public/kuliah/D4/smt 8/Computer vision/tugas_detction/models/traffic_v2.pt")

# Jalankan validasi
metrics = model.val(data="C:/public/kuliah/D4/smt 8/Computer vision/tugas_detction/Dataset CCTV/data.yaml")

# Print metrics
print(f"mAP50:    {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall:    {metrics.box.mr:.4f}")
```

---

### b. Penjelasan Metrics

Beberapa metrics penting yang digunakan:

| Metrics | Penjelasan |
|---|---|
| `mAP50` | Akurasi deteksi pada IoU 50% |
| `mAP50-95` | Rata-rata akurasi dari berbagai threshold IoU |
| `Precision` | Seberapa tepat prediksi model |
| `Recall` | Seberapa banyak objek berhasil terdeteksi |

Semakin tinggi nilai metrics, maka performa model semakin baik.

Contoh output:

```python
mAP50: 0.9210
mAP50-95: 0.7012
Precision: 0.9031
Recall: 0.8812
```

Dari hasil tersebut dapat diketahui bahwa model sudah cukup baik dalam mendeteksi kendaraan pada dataset CCTV.

---

### c. Confusion Matrix

Selain metrics, YOLO juga menghasilkan confusion matrix untuk melihat performa deteksi setiap class.

confusion matrix biasa tersimpan di
```
runs/detect/train/confusion_matrix.png
```

Berikut contoh dari confusion matrix


![Confusion Matrix](confusion_matrix.png)


Confusion matrix digunakan untuk melihat:
- class yang sering benar terdeteksi,
- class yang sering tertukar,
- dan kesalahan prediksi model.

Cara membaca confusion matrix:
- semakin tinggi nilai diagonal utama → semakin baik model,
- jika banyak nilai di luar diagonal → berarti model masih sering salah klasifikasi.

Contohnya:
- mobil diprediksi sebagai mobil → benar,
- motor diprediksi sebagai mobil → salah klasifikasi.

Dari confusion matrix dapat diketahui class mana yang masih perlu diperbaiki pada dataset atau training model.

---

### d. Visualisasi Hasil Prediksi

Selain melihat metrics, evaluasi juga dilakukan dengan melihat hasil prediksi model secara langsung pada gambar validation.

Berikut kode yang digunakan:

```python
# Jalankan prediksi dengan visualisasi
results = model.predict(
    source="C:/public/kuliah/D4/smt 8/Computer vision/tugas_detction/Dataset CCTV/valid/images",
    save=True,
    conf=0.5,
    project="runs/debug",
    name="visual_eval"
)

print(f"Predictions saved to: runs/debug/visual_eval/")
```

---

### e. Penjelasan Visualisasi Prediksi

Pada tahap ini model akan:
- membaca gambar validation,
- mendeteksi objek kendaraan,
- lalu menggambar bounding box pada hasil prediksi.

Parameter penting yang digunakan:

| Parameter | Fungsi |
|---|---|
| `source` | Folder gambar validation |
| `save=True` | Menyimpan hasil prediksi |
| `conf=0.5` | Threshold confidence minimum |
| `project` | Folder output |
| `name` | Nama hasil evaluasi |

Hasil prediksi nantinya akan tersimpan pada folder:

```text
runs/debug/visual_eval/
```

---

### f. Hasil Visualisasi Prediksi



![Hasil Prediksi](validation_image.jpg)


Dari visualisasi ini dapat dilihat:
- apakah bounding box sudah tepat,
- apakah objek terdeteksi dengan benar,
- dan apakah masih ada objek yang terlewat.

---

### g. Perbandingan Ground Truth dan Prediction

Evaluasi berikutnya dilakukan dengan membandingkan:
- ground truth (label asli dataset),
- dan hasil prediksi model.

Pada visualisasi ini:
- Ground Truth ditampilkan warna hijau
- Prediction ditampilkan warna merah

Tujuannya supaya lebih mudah melihat apakah posisi dan label prediksi model sudah sesuai dengan anotasi asli.

---

### h. Kode Ground Truth vs Prediction

```python
"""
compare_gt_pred.py - Bandingkan Ground Truth vs Prediction
"""
import cv2
import numpy as np
from pathlib import Path

def compare_gt_vs_pred(image_path: str, label_path: str, model, class_names: list):
    """
    Visualisasi ground truth (hijau) vs prediction (merah)
    """
    # Load image
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    
    # Draw ground truth (HIJAU)
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            class_id = int(parts[0])
            x_center, y_center, width, height = map(float, parts[1:5])
            
            # Convert normalized to pixel
            x1 = int((x_center - width/2) * w)
            y1 = int((y_center - height/2) * h)
            x2 = int((x_center + width/2) * w)
            y2 = int((y_center + height/2) * h)
            
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"GT: {class_names[class_id]}", 
                       (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Draw predictions (MERAH)
    results = model.predict(image_path, verbose=False)[0]
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        class_id = int(box.cls[0])
        conf = float(box.conf[0])
        
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img, f"Pred: {class_names[class_id]} {conf:.2f}", 
                   (x1, y2+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    return img

# Usage
from ultralytics import YOLO

model = YOLO("C:/public/kuliah/D4/smt 8/Computer vision/tugas_detction/models/traffic_v1.pt")
class_names = model.names

for img_path in Path("C:/public/kuliah/D4/smt 8/Computer vision/tugas_detction/Dataset CCTV/valid/images").glob("*.jpg"):
    label_path = str(img_path).replace("images", "labels").replace(".jpg", ".txt")

    result_img = compare_gt_vs_pred(
        str(img_path),
        label_path,
        model,
        class_names
    )

    cv2.imwrite(f"debug/{img_path.name}", result_img)

print("Comparison images saved to debug/")
```

---

### i. Hasil Ground Truth vs Prediction


Pada hasil ini:
- kotak hijau menunjukkan label asli dataset,
- kotak merah menunjukkan hasil prediksi model.

Jika posisi kotak merah mendekati kotak hijau, maka model dapat dikatakan memiliki performa deteksi yang baik.


## 4. Implementasi Deteksi Kendaraan

Setelah model selesai dilatih dan dievaluasi, langkah berikutnya adalah implementasi model untuk mendeteksi kendaraan secara langsung pada video CCTV.

Pada tahap ini model YOLO digunakan untuk:
- membaca video,
- mendeteksi kendaraan pada setiap frame,
- memberikan bounding box,
- serta menampilkan label dan confidence score secara realtime.

Implementasi ini bertujuan untuk melihat bagaimana performa model ketika digunakan pada kondisi nyata.

---

### a. Library yang Digunakan

Pada implementasi ini digunakan beberapa library:

| Library | Fungsi |
|---|---|
| `OpenCV` | Membaca dan menampilkan video |
| `Ultralytics YOLO` | Menjalankan model deteksi |
| `Supervision` | Membantu visualisasi bounding box dan label |

---

### b. Kode Implementasi

Berikut adalah kode implementasi deteksi kendaraan:

```python
import cv2
from ultralytics import YOLO
import supervision as sv


def run_detection(video_path, model_path):

    # Load model
    model = YOLO(model_path)

    # Open video
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error opening video")
        return

    # Annotators
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # YOLO inference
        results = model(frame)[0]

        # Convert to supervision format
        detections = sv.Detections.from_ultralytics(results)

        # Draw boxes
        annotated_frame = box_annotator.annotate(
            scene=frame.copy(),
            detections=detections
        )

        # Draw labels
        annotated_frame = label_annotator.annotate(
            scene=annotated_frame,
            detections=detections,
            labels=[
                f"{model.names[class_id]} {confidence:.2f}"
                for class_id, confidence
                in zip(detections.class_id, detections.confidence)
            ]
        )

        # Show result
        cv2.imshow("Traffic Detection", annotated_frame)

        # Press q to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


video_path = "C:/public/kuliah/D4/smt 8/Computer vision/tugas_detction/videos/traffic_sample_1.mp4"

model_path = ("C:/public/kuliah/D4/smt 8/Computer vision/tugas_detction/models/traffic_v2.pt")

run_detection(video_path, model_path)
```

---

### c. Penjelasan Singkat Program

Program dimulai dengan:
1. memuat model YOLO hasil training,
2. membuka video menggunakan OpenCV,
3. membaca frame video secara terus menerus,
4. menjalankan deteksi objek pada setiap frame,
5. lalu menampilkan hasil deteksi ke layar.

Pada setiap frame:
- model akan mendeteksi kendaraan,
- membuat bounding box,
- dan menampilkan label beserta confidence score.

Contoh label yang muncul:
- `car 0.92`
- `motorcycle 0.88`
- `truck 0.95`

Angka tersebut menunjukkan tingkat keyakinan model terhadap hasil deteksi.

---

### d. Output Implementasi

Hasil implementasi akan menampilkan:
- video realtime,
- bounding box kendaraan,
- label class,
- dan confidence score.

Bounding box akan muncul mengikuti posisi kendaraan yang terdeteksi pada video.

Program dapat dihentikan dengan menekan tombol:

```text
q
```

---

### e. Hasil Implementasi Deteksi

Berikut gambar hasil implementasi deteksi kendaraan:


![Hasil Implementasi](image_detection.png)


Dari hasil implementasi dapat dilihat bahwa model mampu:
- mendeteksi kendaraan secara realtime,
- membedakan jenis kendaraan,
- dan mengikuti pergerakan objek pada video CCTV.

Tahap implementasi ini menjadi dasar sebelum masuk ke proses penghitungan jumlah kendaraan secara otomatis.


## 5. Penghitungan Kendaraan dan Tracking Objek

Setelah model berhasil mendeteksi kendaraan pada video CCTV, langkah berikutnya adalah melakukan tracking dan penghitungan objek kendaraan.

Pada tahap ini sistem tidak hanya mendeteksi kendaraan, tetapi juga:
- memberikan ID unik pada setiap kendaraan,
- mengikuti pergerakan kendaraan antar frame,
- dan menampilkan informasi kendaraan secara realtime.

Tracking diperlukan supaya kendaraan yang sama tidak dihitung berulang kali setiap frame.

---

### a. Konsep Tracking Kendaraan

Pada implementasi ini digunakan:
- **YOLOv8** → untuk mendeteksi kendaraan
- **ByteTrack** → untuk tracking objek
- **Supervision** → untuk visualisasi bounding box dan label

Setiap kendaraan yang terdeteksi akan diberikan:
- bounding box,
- label,
- dan tracker ID.

Contohnya:

```text
#12 0 km/h
```

Artinya:
- `#12` → ID kendaraan
- `0 km/h` → placeholder estimasi kecepatan

Karena tracking aktif, kendaraan yang sama akan tetap memiliki ID yang sama selama masih terdeteksi pada video.

---

### b. Kode Penghitungan dan Tracking Kendaraan

```python
import cv2
from ultralytics import YOLO
import supervision as sv
import numpy as np


def setup_perspective():
    """
    Setup perspective transform points
    """

    src_points = np.array([
        [100, 300],
        [500, 300],
        [400, 200],
        [200, 200]
    ], dtype=np.float32)

    dst_points = np.array([
        [0, 20],
        [20, 20],
        [20, 0],
        [0, 0]
    ], dtype=np.float32)

    return src_points, dst_points


def load_components(model_path):
    """
    Load model, tracker, and annotators
    """

    model = YOLO(model_path)

    tracker = sv.ByteTrack()

    box_annotator = sv.BoxAnnotator()

    label_annotator = sv.LabelAnnotator()

    return model, tracker, box_annotator, label_annotator


def process_frame(
    frame,
    model,
    tracker,
    box_annotator,
    label_annotator,
    src_points
):
    """
    Process single frame
    """

    # YOLO inference
    results = model(frame, verbose=False)[0]

    # Convert detections
    detections = sv.Detections.from_ultralytics(results)

    # Tracking
    detections = tracker.update_with_detections(detections)

    # Labels
    labels = []

    for tracker_id in detections.tracker_id:

        # Placeholder speed
        labels.append(f"#{tracker_id} 0 km/h")

    # Draw boxes
    annotated_frame = box_annotator.annotate(
        scene=frame.copy(),
        detections=detections
    )

    # Draw labels
    annotated_frame = label_annotator.annotate(
        scene=annotated_frame,
        detections=detections,
        labels=labels
    )

    # Draw ROI area
    cv2.polylines(
        annotated_frame,
        [src_points.astype(np.int32)],
        True,
        (0, 0, 255),
        2
    )

    return annotated_frame


def run_speed_estimation(video_path, model_path):
    """
    Main speed estimation pipeline
    """

    # Load video
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error opening video")
        return

    # Setup perspective
    src_points, dst_points = setup_perspective()

    # Load YOLO + tracker
    model, tracker, box_annotator, label_annotator = load_components(model_path)

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # Process frame
        annotated_frame = process_frame(
            frame,
            model,
            tracker,
            box_annotator,
            label_annotator,
            src_points
        )

        # Show output
        cv2.imshow(
            "Speed Estimation",
            annotated_frame
        )

        # Quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

video_path = "C:/public/kuliah/D4/smt 8/Computer vision/tugas_detction/videos/traffic_sample_1.mp4"

model_path = ("C:/public/kuliah/D4/smt 8/Computer vision/tugas_detction/models/traffic_v2.pt")

run_speed_estimation(
    video_path,
    model_path
)
```

---

### c. Penjelasan Program

Program dimulai dengan:
1. membuka video CCTV,
2. memuat model YOLO,
3. menjalankan deteksi kendaraan,
4. melakukan tracking menggunakan ByteTrack,
5. lalu menampilkan hasil tracking secara realtime.

Setiap frame akan diproses menggunakan fungsi:

```python
process_frame()
```

Pada fungsi ini sistem akan:
- mendeteksi kendaraan,
- memberikan tracker ID,
- menggambar bounding box,
- dan menampilkan label kendaraan.

---

### d. Region of Interest (ROI)

Pada implementasi ini juga digunakan area ROI (*Region of Interest*).

ROI digunakan untuk menentukan area jalan yang ingin diamati oleh sistem.

Area ROI digambar menggunakan:

```python
cv2.polylines()
```

Sehingga sistem dapat fokus pada area tertentu dan mengurangi deteksi yang tidak diperlukan di luar jalan.

---

### e. Tracking Menggunakan ByteTrack

ByteTrack digunakan agar kendaraan yang sama tetap memiliki ID yang sama saat bergerak antar frame.

Contohnya:
- frame 1 → mobil memiliki ID `#5`
- frame 2 → mobil masih menggunakan ID `#5`

Dengan cara ini kendaraan tidak dihitung berulang kali setiap frame.

Tracking sangat penting pada sistem:
- traffic monitoring,
- vehicle counting,
- dan speed estimation.

---

### f. Output Sistem

Hasil implementasi akan menampilkan:
- video realtime,
- bounding box kendaraan,
- tracker ID,
- dan area ROI.

Contoh tampilan label:

```text
#3 0 km/h
#8 0 km/h
#12 0 km/h
```

Program dapat dihentikan dengan menekan tombol:

```text
q
```

---

### g. Hasil Penghitungan dan Tracking

Berikut gambar hasil tracking kendaraan:


![Tracking Kendaraan](image_count.png)

Dari hasil implementasi dapat dilihat bahwa:
- sistem mampu mendeteksi kendaraan,
- mengikuti pergerakan kendaraan,
- dan memberikan ID unik pada setiap objek secara realtime.

Tahap ini menjadi dasar untuk pengembangan sistem yang lebih lanjut seperti:
- vehicle counting otomatis,
- estimasi kecepatan kendaraan,
- dan analisis lalu lintas secara realtime.