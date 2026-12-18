# Indian Food / Dance / Cultural Image Classification + Zero-Shot

Inspired by: Google Photos, Meta AI

Fine-tuned EfficientNet/ResNet baseline, CLIP zero-shot extension (add new classes with text only), Grad-CAM explanations and a Streamlit app.

## Why this project matters
Photo apps and AI assistants must recognise culturally specific content. This project shows an accurate, explainable classifier that can also extend to new classes without retraining.

## Architecture
![Architecture](docs/Indian-Cultural-Image-Classification-Architecture.png)

Full documentation: [docs/Indian-Cultural-Image-Classification-Documentation.pdf](docs/Indian-Cultural-Image-Classification-Documentation.pdf)

## Tech stack
Python, PyTorch, torchvision, OpenCLIP, scikit-learn, Streamlit

## Data layout
`data/train|val|test/<class_name>/*.jpg` (one folder per class)

## How to run
```bash
pip install -r requirements.txt
python indian_cultural_classifier.py train    --data data --out runs/food --epochs 15
python indian_cultural_classifier.py evaluate --data data --out runs/food --domain food
streamlit run indian_cultural_classifier.py
```

## Results
Run `evaluate` and paste your measured accuracy, macro-F1 and zero-shot comparison here.

## License
MIT
