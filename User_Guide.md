# User Guide — Flower Classification Using Deep Learning

This guide explains how to launch, use, and stop the Flower Classification web application on Windows.

---

## 1. Prerequisites

- Windows 10 or Windows 11
- Python 3.11.9 (already configured in `.venv`)
- The trained model file at `models/Flower_Final_EfficientNet.keras`

---

## 2. How to Start the Application

### Option A: Double-Click Launch (Recommended)
1. Open the project folder: `Flower_Prediction`.
2. Double-click **`run_app.bat`**.
3. A terminal window will open, activate `.venv`, and start Streamlit.
4. Your default web browser will automatically open the application at `http://localhost:8501`.

### Option B: Manual Terminal Launch
1. Open PowerShell or Command Prompt in the project folder.
2. Activate the virtual environment:
   ```powershell
   .venv\Scripts\activate
   ```
3. Run the Streamlit app:
   ```powershell
   streamlit run app.py
   ```
4. If the browser does not open automatically, visit `http://localhost:8501`.

> **Note:** This is a local application running on your computer (`localhost`). It is not publicly accessible over the internet.

---

## 3. How to Use the Application

1. **Upload an Image:** Click **Browse files** (or drag and drop an image) in the upload box. Supported formats are **JPG, JPEG, PNG, and WEBP**.
2. **View the Prediction:** The uploaded image appears on the left. The predicted flower class and confidence percentage appear on the right.
3. **Inspect Class Probabilities:** A horizontal bar chart shows the model's probability distribution across all five supported classes:
   - Frangipani
   - Hibiscus
   - Lotus
   - Marigold
   - Rose

---

## 4. Understanding the Results & Limitations

- **Five-Class Scope:** The model is trained exclusively on five flower classes (Frangipani, Hibiscus, Lotus, Marigold, Rose). Any other flower or object will still be assigned to one of these five classes.
- **Confidence Score:** A high confidence percentage indicates strong similarity to the training examples for that class, but it does not guarantee correctness—especially for blurry, distant, or cluttered images.

---

## 5. How to Stop the Application

1. Switch to the terminal / command prompt window where Streamlit is running.
2. Press **`Ctrl + C`** to stop the server.
3. Close the terminal window.
