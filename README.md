# Rhosigma Attendance System - Quick Start Guide

## 🚀 How to Run

### Step 1: Make sure Flask server is running
```bash
cd C:\Users\Administrator\Downloads\YOLO_detection
python app.py
```

You should see:
```
Loading face embeddings...
SUCCESS: Loaded 5 people, 25 embeddings
Starting Flask server...
Access at: http://127.0.0.1:8080
* Running on http://127.0.0.1:8080
```

### Step 2: Open in Browser
Go to: http://127.0.0.1:8080

## 🎯 What You'll See

- **Left Side**: Live webcam feed with face detection
- **Right Side**: Attendance records in table format
- **Header**: Rhosigma branding with live stats

## 🎮 How to Use

1. **Click "Start Recognition"** - Camera activates
2. **Faces detected** - Names appear on video feed
3. **Attendance records** - Automatically added to table:
   ```
   #  Name     Check In   Check Out   Date       Status
   1  John     16:01:47   -           2026-04-17 Present
   ```

## 🔧 Features

✅ **Real-time face recognition**
✅ **Automatic attendance tracking**
✅ **DataFrame-style table display**
✅ **Start/Stop controls**
✅ **Live statistics**
✅ **Responsive design**

## 🐛 Troubleshooting

**Camera not working:**
- Allow camera permissions in browser
- Make sure no other app uses webcam
- Try refreshing the page

**No attendance records:**
- Click "Start Recognition" first
- Ensure faces are visible
- Check if embeddings are loaded

**Page not loading:**
- Make sure Flask server is running
- Try http://localhost:8080
- Check firewall settings

---

**Ready to test?** Open http://127.0.0.1:8080 and click "Start Recognition"! 🚀