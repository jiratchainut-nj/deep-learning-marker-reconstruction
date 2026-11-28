# วิธีอัปโหลด GitHub (สำหรับ Windows / VS Code)

ไฟล์ชุดนี้เตรียม Source Code และ Notebook พร้อมแล้ว แต่ยัง **ไม่ได้ขึ้น GitHub** จนกว่าจะ Push จากบัญชีของคุณ

1. เข้า https://github.com/new แล้วสร้าง Repository ชื่อ `deep-learning-marker-reconstruction` เลือก **Private** ก่อน (หากตรวจสิทธิ์ Dataset แล้วจึงเปลี่ยนเป็น Public ได้) โดย **ไม่ต้อง** ติ๊ก Initialize with README เพราะมี README อยู่แล้ว
2. แตก ZIP นี้ แล้วเปิด PowerShell ในโฟลเดอร์ที่มี README.md
3. รันคำสั่งด้านล่าง (เปลี่ยน `YOUR_USERNAME` เป็นชื่อ GitHub ของคุณ):

```powershell
git init
git branch -M main
git add .
git status
git commit -m "Initial course project upload"
git remote add origin https://github.com/YOUR_USERNAME/deep-learning-marker-reconstruction.git
git push -u origin main
```

หาก `git commit` ขอชื่อ/อีเมล ให้ตั้งด้วย `git config --global user.name "Your Name"` และ `git config --global user.email "your-email@example.com"` (ใช้อีเมล no-reply ของ GitHub ได้)

**สำคัญ:** อย่าอัปโหลด Raw Dataset, ข้อมูลอาสาสมัคร หรือ `.osim` ของเจ้าของชุดข้อมูลโดยยังไม่ตรวจสิทธิ์เผยแพร่ และอย่าใช้ `git add -f` กับไฟล์ที่ `.gitignore` กันไว้

Repository นี้ไม่มีไฟล์ `.pt`; ต้อง Train โมเดลใหม่หรือจัดเก็บ Checkpoint แบบได้รับอนุญาตต่างหาก จึงรัน Gradio ทำนายจริงได้

## แก้ปัญหา Path หลัง Clone GitHub

ตรวจจากโฟลเดอร์ Repository:

```powershell
python check_paths.py
python 7_Gradio_App.py --check
```

ตัวค้นหา Path ใหม่รองรับโครงสร้าง `Deep Learning/Project/Data_v3` คู่กับ
`Deep Learning/Deep_Learning_Final_Project/deep-learning-marker-reconstruction`.
หากหาไม่พบ ให้กำหนด `$env:PHASE2_OUTPUT_DIR` ตาม README.md และรันคำสั่งใหม่
ใน PowerShell หน้าต่างเดียวกัน

หลังนำไฟล์ที่แก้แล้วมาทับโฟลเดอร์ GitHub ในเครื่อง ให้ Push อัปเดตด้วย:

```powershell
git add .
git commit -m "Fix portable data and model paths"
git push origin main
```
