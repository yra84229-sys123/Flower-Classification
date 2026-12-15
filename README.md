# Flower Classification Using Deep Learning

## 1. Project Overview

This project develops a deep learning model to classify five different types of flowers using CNN and transfer learning techniques.

## 2. Flower Classes

- Frangipani
- Hibiscus
- Lotus
- Marigold
- Rose

## 3. Dataset

The cleaned dataset contains 2,948 flower images.

| Dataset | Images |
|---|---:|
| Training | 2,061 |
| Validation | 440 |
| Testing | 447 |
| Total | 2,948 |

Dataset preparation includes image verification, manual cleaning, duplicate detection, data splitting, and data augmentation.

## 4. Technologies

- Python
- TensorFlow and Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- ImageHash

## 5. Model Architectures

- MobileNetV2
- EfficientNetB0
- Fine-tuned EfficientNetB0

## 6. Final Model Results

| Metric | Result |
|---|---:|
| Training Accuracy | 96.22% |
| Validation Accuracy | 95.00% |
| Test Accuracy | 95.97% |
| Training Loss | 0.1358 |
| Validation Loss | 0.1990 |
| Test Loss | 0.1598 |

## 7. Test Per-Class Recall

| Flower | Recall |
|---|---:|
| Frangipani | 97.73% |
| Hibiscus | 95.56% |
| Lotus | 96.63% |
| Marigold | 94.44% |
| Rose | 95.56% |

## 8. External Evaluation

| Evaluation | Result |
|---|---:|
| External Test (79 images) | 82.28% |
| Fresh Test (105 images) | 78.10% |
| Garden Rose Recall (28 images) | 100.00% |
| Garden Rose Scope (118 images) | 90.68% |

The Garden Rose Scope is a supplementary evaluation defined after reviewing earlier results, rather than a completely untouched independent test.

## 9. Final Model

The selected model is fine-tuned EfficientNetB0.

Model path: `models/Flower_Final_EfficientNet.keras`

Input size: 224 × 224 × 3

Output: Five flower classes.

## 10. Project Files

- `app.py` — Streamlit web application for interactive flower classification
- `run_app.bat` — Windows launcher script (activates `.venv` and starts Streamlit)
- `Final_Demo.ipynb` — Final demonstration notebook
- `Dataset_Cleaning.ipynb` — Dataset preparation and cleaning
- `CNN_Clean.ipynb` — MobileNetV2 training
- `EfficientNet.ipynb` — EfficientNetB0 training and fine-tuning
- `Plot.ipynb` — Data visualization and model comparison
- `Predict.ipynb` — Flower prediction and external evaluation
- `User_Guide.md` — Step-by-step instructions for running and using the app
- `Model_Results.md` — Recorded evaluation metrics and visual artifacts
- `Project_Report.docx` — Formal academic project report

## 11. Installation & Environment Setup

This project uses Python 3.11.9 and TensorFlow 2.21.0 inside the `.venv` virtual environment.

If you are setting up the environment from scratch on Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 12. Running the Application

### Quick Start (Windows)
Double-click `run_app.bat` in the project folder. It activates `.venv` and launches the Streamlit app at `http://localhost:8501`.

### Manual Launch
```powershell
.venv\Scripts\activate
streamlit run app.py
```

To stop the application, press `Ctrl + C` in the terminal window.

> **Note:** The application runs locally on `http://localhost:8501` and is not publicly accessible over the internet.

## 13. Troubleshooting

- **`.venv` not found:** Create the virtual environment with `python -m venv .venv` and install dependencies with `pip install -r requirements.txt`.
- **Model file not found:** Ensure `models/Flower_Final_EfficientNet.keras` exists in the `models/` directory.
- **Invalid image error:** Use a valid JPG, JPEG, PNG, or WEBP image.

## 14. Limitations

The model performs well on the original test dataset but has lower performance on unfamiliar images, especially wild roses, distant flowers, and complex backgrounds.

## 15. Conclusion

Fine-tuned EfficientNetB0 achieved the highest test accuracy of 95.97% among the evaluated models. All five classes achieved recall above 90% on the original test dataset. Further improvements in dataset diversity could improve generalization.

