# 📦 Blink Detector

![Banner](assets/banner.png)

[![Python](https://img.shields.io/badge/python-3.8%2B-blue?logo=python)](https://www.python.org/)
![OpenCV](https://img.shields.io/badge/OpenCV-Contrib-green?logo=opencv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![Platform](https://img.shields.io/badge/platform-windows%20%7C%20linux-lightgrey)
![Status](https://img.shields.io/badge/status-active-brightgreen)
![Made by Heleena Robert](https://img.shields.io/badge/by-Heleena%20Robert-ffb6c1?style=flat-square&logo=github)

---

## ✨ Overview

A real-time **Eye Blink Detection System** that uses facial landmark detection and eye aspect ratio (EAR) to detect user blinks via webcam. Ideal for:

- Attention monitoring
- Accessibility tools
- Human-Computer Interaction (HCI) experiments

The project features live plotting of EAR values, automatic calibration, and blink alerts with optional sound.

---

## 🚀 Key Features

- 🧠 Facial landmark detection using OpenCV
- 📉 Eye Aspect Ratio (EAR) calculation with real-time visualization
- 🕵️‍♀️ Blink counter with state transition logic
- 🎧 Optional audio feedback on blink using `pygame`
- 🖥️ Runs on webcam feed in real-time

---

## 📁 Folder Structure

```bash
Blink-Detector/
│
├── assets/
│   └── banner.png              # Project banner image
│
├── model/
│    ├── res10_300x300_ssd_iter_140000.caffemodel
│    ├── deploy.prototxt
│    └── lbfmodel.yaml          # Download this file from releases
│
├── blink_detector.py           # Main script
│
├── requirements.txt            # Required libraries
├── .gitignore                  # Git ignored files
├── README.md                   
└── LICENSE                     # MIT License
```

---

## 🧪 Requirements

Install required libraries using pip:

```bash
pip install -r requirements.txt
```

You also need to place the following model files in the `model/` folder:

- `res10_300x300_ssd_iter_140000.caffemodel`
- `deploy.prototxt`
- `lbfmodel.yaml`

---

## 📥 Model Download

Due to GitHub file size limits, the `ibfmodel.yaml` file is hosted in the **Releases** section of this repository.

1. Go to the [Releases page](https://github.com/HeleenaRobert/blink-detector/releases/latest) of this repo.
2. Download the `ibfmodel.yaml` file from the latest release.
3. Place it inside the **`models/`** folder before running the application.

---

## 🎮 How it Works

1. **Connect Webcam** 📸
2. **Run the program**:

   ```bash
   python blink_detector.py
   ```

3. The first few frames are used for EAR calibration
4. As EAR drops and rises, the state switches from open ➝ closed ➝ open (indicating a blink)
5. Real-time EAR graph and blink counter are displayed
6. Optional sound (`click.wav`) plays when a blink is detected

> Press `q` anytime to quit the program.

---

## 📊 EAR Plot

- The **Eye Aspect Ratio (EAR)** is plotted in real-time
- Blinks are detected using EAR threshold crossing logic
- Visual and audible feedback help verify detection

---

## 🔒 License

This project is licensed under the MIT License.  
See the [LICENSE](LICENSE) file for details.

---

## 👩‍💻 Author

**Heleena Robert**  
[GitHub](https://github.com/HeleenaRobert)
