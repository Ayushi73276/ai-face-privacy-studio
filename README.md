# 🕶️ AI Smart Face Blur & Privacy Studio

**AI Smart Face Blur & Privacy Studio** is a modular Computer Vision web application built with **Python**, **OpenCV**, and **Streamlit** that automatically detects faces in uploaded images and anonymizes them using customizable **Gaussian Blur** or **Mosaic Pixelation** filters.

Designed with a clean multi-module architecture (`src/detector.py`, `src/filters.py`, `tests/test_vision.py`, and `app.py`), the tool helps creators, journalists, and organizations protect personal identities before sharing images publicly.

## ✨ Key Features
- **Multi-Face Detection:** Uses OpenCV Haar Cascades with histogram equalization to detect single or multiple faces accurately.
- **3 Visual Modes:** Switch seamlessly between Gaussian Privacy Blur, Mosaic Pixelation, and Bounding-Box Inspection.
- **One-Click PNG Export:** Download the processed, privacy-safe image directly from the browser.

## 🚀 How to Run & Test
1. Install dependencies: `pip install -r requirements.txt`
2. Run unit tests: `python -m pytest`
3. Launch app: `streamlit run app.py`
