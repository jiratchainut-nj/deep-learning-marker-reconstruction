# แก้ปัญหา Path — Deep Learning Marker Reconstruction (GitHub)

ตรวจแก้โดยใช้โครงสร้างโฟลเดอร์ที่แจ้งไว้:

```text
C:\Users\Jirat\OneDrive\Desktop\MU\Y1Term1\Deep Learning\
├── Project\Data_v3\
│   ├── 02_markerbased_data\
│   └── phase2_outputs\
└── Deep_Learning_Final_Project\deep-learning-marker-reconstruction\
    ├── project_paths.py              (เพิ่มใหม่)
    ├── check_paths.py                (เพิ่มใหม่)
    ├── 7_Gradio_App.py               (แก้แล้ว)
    └── *.ipynb                       (แก้แล้วทั้ง 8 ไฟล์)
```

## ติดตั้งไฟล์แก้ไข

1. ปิด VS Code Jupyter Kernel หรือ Stop Gradio ที่กำลังทำงานอยู่
2. สำรองโฟลเดอร์ Repository เดิมก่อน (ไฟล์ Dataset/Checkpoint อยู่คนละที่ ไม่ต้องย้าย)
3. แตก ZIP แล้ว **คัดลอกไฟล์ภายใน ZIP** ไปวางทับไฟล์ในโฟลเดอร์ `deep-learning-marker-reconstruction`
4. เปิด PowerShell จากในโฟลเดอร์ Repository แล้วรัน

```powershell
python check_paths.py
python 7_Gradio_App.py --check
python 7_Gradio_App.py
```

ต้องเห็น `[OK] Phase 2 output` และ `[OK] Phase 3 original BiGRU`, `[OK] Phase 6 fine-tuned BiGRU` เพื่อใช้ Gradio ที่โหลด Checkpoint จริง

ถ้า `python` เป็นคนละตัวกับที่ลง PyTorch ให้ใช้ Python เดิม:

```powershell
& "C:\Users\Jirat\AppData\Local\Python\pythoncore-3.14-64\python.exe" check_paths.py
& "C:\Users\Jirat\AppData\Local\Python\pythoncore-3.14-64\python.exe" 7_Gradio_App.py --check
```

## กรณีหา Phase 2 ไม่เจอ

รัน **ใน PowerShell หน้าต่างเดียวกัน** ก่อนเปิดแอปหรือ Jupyter:

```powershell
$env:DATA_V3_DIR = "C:\Users\Jirat\OneDrive\Desktop\MU\Y1Term1\Deep Learning\Project\Data_v3"
$env:PHASE2_OUTPUT_DIR = "C:\Users\Jirat\OneDrive\Desktop\MU\Y1Term1\Deep Learning\Project\Data_v3\phase2_outputs"
$env:RSCRIPT_EXE = "C:\Program Files\R\R-4.6.2\bin\Rscript.exe"
python check_paths.py
```

`RSCRIPT_EXE` มีไว้สำหรับ imputeTS เท่านั้น ถ้าไม่ใช้ R ให้ข้ามได้ ส่วน `.osim` เป็น Baseline เสริมและไม่จำเป็นสำหรับ Gradio BiGRU

## อัปเดต Repository เดิมบน GitHub

หลังวางไฟล์แก้ไขแล้ว (ไม่ต้อง `git init` ใหม่):

```powershell
git status
git add .
git commit -m "Fix portable project paths"
git push origin main
```

> หมายเหตุ: โค้ดได้รับการตรวจ Syntax และทดสอบการค้นหาไฟล์ด้วยโครงสร้างโฟลเดอร์จำลองแล้ว แต่ไม่ได้รันกับ Dataset, Checkpoint และ Environment บนเครื่อง Windows ของคุณโดยตรง หาก `--check` ยังมี Error โปรดส่ง Traceback ล่าสุดเพื่อตรวจเหตุอื่นที่ไม่ใช่ Path
