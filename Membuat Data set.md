# MEMBUAT DATASET UNTUK YOLO

## 1. Ekstraksi Video Menjadi Frame

Dalam pembuatan dataset untuk model computer vision seperti YOLO, hal pertama yang dibutuhkan adalah kumpulan gambar. Karena sumber datanya berasal dari video CCTV, maka video tersebut harus dipecah dulu menjadi gambar-gambar per frame.

Proses ini disebut **ekstraksi frame**, yaitu mengambil beberapa gambar dari video dalam jeda waktu tertentu. Tujuannya supaya gambar bisa digunakan untuk proses anotasi dan training model.

Biasanya, frame diambil sekitar **1 frame per detik (1 FPS)**. Kenapa tidak semua frame diambil? Karena video CCTV umumnya punya banyak frame yang isinya hampir sama. Misalnya video memiliki 30 FPS, berarti dalam 1 detik ada 30 gambar yang kebanyakan tidak jauh berbeda. Kalau semuanya dipakai:

- jumlah data jadi terlalu banyak,
- penyimpanan cepat penuh,
- proses anotasi jadi lama,
- dan dataset malah terlalu banyak gambar duplikat.

Dengan mengambil 1 frame per detik, gambar yang didapat masih cukup bervariasi tetapi tidak terlalu banyak yang mirip. Jadi dataset lebih efisien dan tetap bagus untuk training model.

Selain itu, kualitas video juga berpengaruh. Video dengan resolusi yang lebih jelas akan menghasilkan frame yang lebih bagus sehingga objek seperti mobil, motor, atau truk lebih mudah dikenali saat proses anotasi.

Hasil dari tahap ini nantinya berupa kumpulan gambar yang akan dipilih dan diberi label pada tahap berikutnya.

untuk file video dapat di ambil dari url ini
```url
https://drive.google.com/file/d/1JjKy_-3JiqU7MZcktHVzDkrDOQrKXBpe/view?usp=drive_link
```

---

### Contoh Kode Ekstraksi Frame

```python
import cv2
import os

def extract_diverse_frames(video_path, output_dir,
                           frames_per_second=1,
                           prefix="video"):

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    interval = int(fps / frames_per_second)

    frame_count = 0
    saved_count = 0

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        if frame_count % interval == 0:
            filename = f"{prefix}_{saved_count:04d}.jpg"

            cv2.imwrite(
                os.path.join(output_dir, filename),
                frame
            )

            saved_count += 1

        frame_count += 1

    cap.release()

    print(f"Saved {saved_count} frames")

extract_diverse_frames(
    "video_path",
    "folder_hasil_gambar",
    frames_per_second=1,
    prefix="traffic1"
)

```

# 2. Proses Anotasi dan Pembuatan Dataset di Roboflow

Setelah gambar hasil ekstraksi frame selesai disiapkan, langkah berikutnya adalah melakukan anotasi dan pembuatan dataset menggunakan Roboflow. Platform ini digunakan karena mempermudah proses pengelolaan dataset mulai dari upload gambar, anotasi objek, sampai pembagian dataset untuk training model YOLO.


## a. Membuat Project Baru

Langkah pertama adalah membuat project baru di Roboflow dengan menekan tombol **Create Project**.

Pada tahap ini terdapat beberapa pengaturan yang perlu diisi, seperti:

- **Project Name** → nama project dataset
- **Project Type** → pilih **Object Detection**
- **Annotation Group** → tempat penyimpanan label anotasi

Karena project ini digunakan untuk mendeteksi kendaraan menggunakan bounding box, maka tipe project yang digunakan adalah **Object Detection**.

Setelah project berhasil dibuat, pengguna akan masuk ke halaman utama project.

---

## b. Upload Dataset

Selanjutnya gambar hasil ekstraksi frame diupload ke dalam project melalui menu **Upload Data**.

Pengguna dapat mengupload banyak gambar sekaligus dengan:
- drag and drop
- atau memilih folder gambar secara langsung

Setelah proses upload selesai, seluruh gambar akan masuk ke halaman dataset dan siap untuk dianotasi.

Sebelum lanjut ke anotasi, biasanya dilakukan pengecekan ulang untuk memastikan:

- gambar tidak blur
- objek masih terlihat jelas
- dan tidak terlalu banyak gambar yang duplikat

Hal ini penting supaya kualitas dataset tetap bagus saat digunakan untuk training model.

---

## c. Proses Anotasi

Setelah gambar berhasil diupload, proses berikutnya adalah anotasi. Anotasi dilakukan melalui menu **Annotate** pada Roboflow.

Pada tahap ini, pengguna memberikan bounding box pada setiap objek yang ingin dideteksi.

Contohnya:
- mobil diberi label `car`
- motor diberi label `motorcycle`
- bus diberi label `bus`
- truk diberi label `truck`

Cara anotasi dilakukan dengan:

1. memilih gambar
2. menarik kotak pada objek
3. lalu memilih label objek yang sesuai

Bounding box harus dibuat seakurat mungkin mengikuti bentuk objek. Jika kotak terlalu besar atau terlalu kecil, model nantinya bisa kesulitan mengenali objek dengan benar.

Selain itu, konsistensi label juga penting. Misalnya semua mobil harus menggunakan label yang sama dan tidak berubah-ubah.

Setelah anotasi selesai, gambar akan tersimpan otomatis ke dalam dataset project.

---

## d. Versioning Dataset

Setelah seluruh gambar selesai dianotasi, langkah berikutnya adalah membuat versi dataset melalui menu **Generate Version** atau **Versioning**.

Tahap versioning ini sangat penting karena pada bagian inilah dataset diproses sebelum digunakan untuk training model.

Di dalam menu versioning terdapat beberapa pengaturan seperti:
- pembagian dataset
- preprocessing
- dan augmentasi data

---

### 1. Pembagian Dataset

Pada bagian ini Roboflow akan membagi dataset menjadi:

- **Train Set** → data untuk melatih model
- **Validation Set** → data untuk mengecek performa model selama training
- **Test Set** → data untuk pengujian akhir

Rasio yang umum digunakan adalah:

#### Opsi 1
- 70% Train
- 20% Validation
- 10% Test

#### Opsi 2
- 80% Train
- 10% Validation
- 10% Test

Pembagian ini dilakukan otomatis oleh Roboflow sehingga data lebih terstruktur dan tidak tercampur.

Semakin banyak data training, biasanya model bisa belajar lebih baik. Tetapi validation dan test tetap penting supaya model tidak hanya menghafal data training saja.

---

### 2. Preprocessing

Pada menu preprocessing terdapat beberapa fitur untuk menyesuaikan dataset sebelum training.

Contohnya seperti:
- resize gambar
- auto-orient
- grayscale
- dan normalisasi ukuran gambar

Biasanya untuk YOLO digunakan ukuran seperti:
- `640x640`
- atau `416x416`

Tujuannya supaya seluruh gambar memiliki ukuran yang sama saat proses training.

---

### 3. Augmentation

Roboflow juga menyediakan fitur augmentasi untuk menambah variasi data secara otomatis.

Contohnya:
- flip gambar
- rotasi
- perubahan brightness
- blur
- dan noise

Augmentasi membantu model agar lebih tahan terhadap berbagai kondisi nyata seperti pencahayaan berbeda atau sudut kamera yang berubah.

Namun augmentasi biasanya digunakan secukupnya agar dataset tidak berubah terlalu ekstrem.

---

## e. Export Dataset

Setelah versioning selesai, Roboflow akan membuat dataset versi baru yang siap digunakan.

Dataset kemudian dapat didownload melalui menu **Export Dataset**.

Pada tahap ini pengguna memilih format dataset sesuai model yang digunakan, misalnya:

- YOLOv5
- YOLOv8
- COCO
- Pascal VOC
- dan lain-lain

Karena project menggunakan YOLO, maka format export yang dipilih adalah format YOLO agar bisa langsung digunakan pada proses training model.