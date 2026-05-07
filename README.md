# Kidney CT Classifier — Local Setup

## Folder structure
```
kidney_app/
├── app.py
├── requirements.txt
├── resnet_roi_correct.keras   ← place your model here
└── templates/
    └── index.html
```

## Setup

1. Download your model from given link and place it in the kidney_app/ folder:
   - https://drive.google.com/file/d/16i9TVDuV0VXU9AvU49xit41U2DgBmxPM/view?usp=drive_link

2. Create a virtual environment:
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the app:
```bash
python app.py
```

5. Open browser at:
```
http://localhost:5000
```

## Notes
- Uses tensorflow-cpu — no GPU required
- First prediction will be slow (~10-15s) as model loads
- Subsequent predictions are faster (~3-5s on CPU)
- For research/demo use only — not a medical device
