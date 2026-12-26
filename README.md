# SMS Spam Detection

A Natural Language Processing (NLP) project that classifies SMS messages as spam or legitimate (ham) using classical machine learning and deep learning.

## Overview

The goal of this project is to develop and evaluate a text classification system that identifies unwanted SMS messages while minimizing false positives.

The project explores classical machine learning and neural network architectures, compares their performance, and provides reusable inference interfaces through a command-line tool and a REST API.

## Results

Models were evaluated on a held-out test split containing 776 SMS messages.

### Classical Machine Learning — LinearSVC

| Metric | Score |
|---|---:|
| Accuracy | 97.81% |
| Precision | 95.51% |
| Recall | 86.73% |
| F1-score | 90.91% |

### Deep Learning — Custom Transformer

| Metric | Score |
|---|---:|
| Accuracy | 98.84% |
| Precision | 97.85% |
| Recall | 92.86% |
| F1-score | 95.29% |

The Transformer achieved a higher F1-score than the classical baseline, indicating a better balance between precision and recall on this dataset.

**Evaluation qualification:** The test results were also used during model comparison and selection. Therefore, these scores should not be interpreted as an entirely independent estimate of generalization performance. Evaluation on a separate external dataset would provide stronger evidence of real-world performance.

## Models and Methodology

### Classical Machine Learning

The following classifiers were implemented and evaluated:

- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Classification (LinearSVC)

Text features include:

- Bag of Words (BoW)
- Term Frequency–Inverse Document Frequency (TF-IDF)

LinearSVC was selected as the classical baseline.

### Deep Learning

The project explores several neural network architectures:

- Simple Recurrent Neural Network (SimpleRNN)
- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)
- Custom Transformer

Keras `TextVectorization` converts raw SMS messages into numerical sequences for neural network processing.

The Transformer was selected as the final deep learning model.

### Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices

Particular attention is given to spam precision and recall because false positives and missed spam messages have different consequences.

## Dataset

This project uses the SMS Spam Collection dataset.

After removing duplicate messages, the dataset contains 5,169 unique messages:

| Class | Number of messages |
|---|---:|
| Ham (legitimate) | 4,516 |
| Spam | 653 |
| **Total** | **5,169** |

The dataset is divided into training, validation, and test sets using stratified splitting to preserve class proportions.

| Split | Number of messages |
|---|---:|
| Training | 3,617 |
| Validation | 776 |
| Test | 776 |
| **Total** | **5,169** |

**Evaluation note:** The test split was used during model comparison and selection. Consequently, it is not an untouched final evaluation set. An independent external dataset is needed for a stronger assessment of generalization.

## Inference

The project provides two interfaces for classifying new SMS messages. Both use the saved Transformer model and its associated text vectorizer.

### Command-Line Interface

From the project root:

```bash
python -m scripts.predict "Congratulations! You have won a free prize."
```

The prediction pipeline returns the predicted class (`spam` or `ham`) and a confidence score.

### REST API

The project includes a FastAPI application with a `/predict` endpoint.

Start the API locally:

```bash
uvicorn src.main:app --host 127.0.0.1 --port 8000
```

Send a prediction request:

```bash
curl -X POST \
  "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Congratulations! You have won a free prize!"}'
```

Example response:

```json
{
  "classified": "spam",
  "confidence": 0.9999825954437256
}
```

The response is illustrative. Actual predictions and confidence values depend on the input message and model output.

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Training

The project separates classical model training from neural network experimentation and Transformer inference.

### Classical Machine Learning

Run the classical model training and evaluation script:

```bash
python -m scripts.train
```

This script handles the classical machine learning workflow.

### Deep Learning

The neural network experiments and Transformer training workflow are implemented in:

```text
notebooks/sms_spam_detection.ipynb
```

The trained Transformer and its associated text vectorizer are stored in the `models/` directory and used by the inference interfaces.

**Note:** The classical training script does not train the Transformer or regenerate its saved artifacts. The neural network training workflow is maintained separately in the notebook.

## Testing

The project includes automated tests for several components, including:

- Data handling
- Text preprocessing
- Embedding utilities
- Model behavior
- Evaluation
- Inference

Run the test suite from the project root:

```bash
python -m pytest -v
```

## Docker Deployment

The project includes a Docker configuration for containerized API deployment.

Build the image:

```bash
docker build -t sms-spam-api:latest .
```

Run the container:

```bash
docker run --rm -p 8000:8000 sms-spam-api:latest
```

Once the container is running, access the API documentation at:

```text
http://localhost:8000/docs
```

The trained Transformer and text vectorizer must be available in the Docker build context for inference to work.

## Project Structure

```text
sms-spam-detection/
│
├── data/
│   ├── raw/
│   └── README.md
│
├── docs/
│   └── methodology.md
│
├── models/
│   ├── text_vectorizer.keras
│   └── transformer.keras
│
├── notebooks/
│   └── sms_spam_detection.ipynb
│
├── reports/
│   └── figures/
│
├── scripts/
│   ├── predict.py
│   └── train.py
│
├── src/
│   ├── models/
│   │   ├── classical.py
│   │   ├── rnn.py
│   │   └── transformer.py
│   ├── config.py
│   ├── data.py
│   ├── embeddings.py
│   ├── evaluation.py
│   ├── features.py
│   ├── inference.py
│   ├── main.py
│   └── preprocessing.py
│
├── tests/
│   ├── test_data.py
│   ├── test_embeddings.py
│   ├── test_evaluation.py
│   ├── test_inference.py
│   ├── test_models.py
│   └── test_preprocessing.py
│
├── .dockerignore
├── Dockerfile
├── pyproject.toml
└── README.md
```

## Limitations

- The dataset is relatively small and primarily contains English SMS messages.
- Real-world spam patterns may differ from those represented in the dataset.
- Model performance may decrease when messages differ significantly from the training data.
- The inference pipeline currently uses a default classification threshold of 0.5.
- The test set was involved in model selection, limiting the independence of the reported results.
- High test-set performance does not guarantee equivalent performance on unseen real-world messages.

## Future Improvements

- Evaluate the model on additional and more recent SMS datasets.
- Perform external evaluation using an independent test dataset.
- Investigate classification thresholds based on application requirements.
- Conduct further error analysis, particularly on false positives and false negatives.
- Improve API monitoring and production reliability.
- Implement continuous integration and automated deployment.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network development |
| scikit-learn | Classical machine learning |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| FastAPI | REST API |
| Uvicorn | ASGI server |
| Docker | Containerization |
| pytest | Automated testing |
| Jupyter Notebook | Experimentation |

## Author

**Farid Karami**

- GitHub: [TheFaridKarami](https://github.com/TheFaridKarami)
- LinkedIn: [Farid Karami](https://www.linkedin.com/in/thefaridkarami/)
