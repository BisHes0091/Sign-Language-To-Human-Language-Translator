#  Sign Language to Human Language Translator

A Python-based application that translates **sign language gestures into human-readable text** in real time.  
In addition to standard sign language gestures, the system can also detect the **traditional Nepali/Indian “Namaste” gesture**, making it culturally inclusive and regionally relevant.

---

## 📌 Features

-  Real-time sign language detection using a camera
-  Converts detected signs into readable text and speech
-  Detects **Namaste gesture** (common in Nepal & India)
-  Uses computer vision and machine learning techniques
-  Fast and lightweight Python implementation
- Simple and user-friendly interface

---

##  Technologies Used

- **Python 3**
- **OpenCV** – for image and video processing
- **MediaPipe / Hand Tracking Library** (if used)
- **NumPy**
- **Machine Learning Model** (for gesture classification)

---

##  How It Works

1. The webcam captures live video input.
2. Hand landmarks and gestures are detected using computer vision.
3. The trained model classifies the gesture.
4. The recognized sign is translated into **human-readable text**.
5. Special gestures like **Namaste** are detected and displayed separately.

---


