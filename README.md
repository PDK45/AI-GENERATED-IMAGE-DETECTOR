# AI Gen Detector (CNN + RNN) - Streamlit App

This project trains a CNN + RNN model on the Hugging Face dataset `prithivMLmods/AI-vs-Deepfake-vs-Real` and provides a Streamlit app to train and predict images.

## Setup (recommended inside a virtualenv)

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows PowerShell
pip install -r requirements.txt
```

## Run training (CLI)
```bash
python main.py
```

## Run the Streamlit app
```bash
streamlit run app.py
```

Open the Streamlit URL (usually http://localhost:8501) to use the UI. The app has two panels: Train model and Predict image. Training saves the best model to `models/best_model.pth`.

Notes:
- Training happens on the machine (CPU by default). Use smaller batch size / fewer epochs on low-end machines.
- The dataset will be downloaded automatically from Hugging Face when you first run training.
- If you want to change image size or architecture, edit `utils.py` and `model.py`.

