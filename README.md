# 🔥 Fire and Smoke Classification Using CNN, Vision Transformer and Hybrid CNN-ViT

## Project Overview

This project explores deep learning approaches for four-class fire and smoke image classification using the D-Fire dataset.

Three model development stages are implemented:

1. **Stage 1:** Convolutional Neural Network (CNN)
2. **Stage 2:** Vision Transformer (ViT)
3. **Stage 3:** Hybrid CNN–ViT with gated feature fusion and ablation study

The models are evaluated using accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, computational cost and robustness tests.

## Dataset

**D-Fire Dataset:** [Kaggle – D-Fire](https://www.kaggle.com/datasets/shubhamkarande13/d-fire)

Four classification categories:

- Normal
- Fire
- Fire and Smoke
- Smoke

The dataset is not included in this repository. Please download it from the original source.

## Project Structure

```text
Fire-and-Smoke-Classification-CNN-ViT/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── notebooks/
|   ├── README.md
│   ├── Stage-1.ipynb
│   ├── Stage-2.ipynb
│   └── Stage-3-Hybrid.ipynb
│
└── results/
    ├── README.md
    ├── confusion matrices
    ├── ROC curves
    ├── accuracy and loss curves
    ├── ablation results
    └── misclassified examples
```

## Implementation Stages

### Stage 1 – CNN Classification

A CNN model is developed using TensorFlow and Keras for four-class fire and smoke classification.

### Stage 2 – Vision Transformer

A pretrained `google/vit-base-patch16-224` model is fine-tuned using PyTorch and Hugging Face Transformers.

### Stage 3 – Hybrid CNN–ViT

A gated feature-fusion architecture combines CNN and ViT embeddings. Ablation experiments investigate the contributions of the CNN branch, ViT branch and fusion module.

## Experimental Results

### Model Comparison

| Model | Accuracy |
|---|---:|
| CNN Only | 57.66% |
| ViT Only | 94.12% |
| Hybrid CNN–ViT | 94.19% |
| Hybrid Without CNN | 95.01% |
| Hybrid Without ViT | 57.39% |
| Hybrid Without Fusion | 94.10% |

### Hybrid Model Metrics

| Metric | Result |
|---|---:|
| Accuracy | 94.19% |
| Macro Precision | 91.66% |
| Macro Recall | 90.41% |
| Macro F1-score | 91.01% |
| Macro ROC-AUC | 98.73% |

### Robustness Evaluation

| Condition | Accuracy |
|---|---:|
| Clean | 94.19% |
| Dim Brightness | 91.31% |
| Brightness Increase | 92.13% |
| Gaussian Noise | 90.76% |
| Low Contrast | 92.29% |

### Results and Visualizations

See the [`results/`](results/) folder for the actual experimental output images, including confusion matrices, ROC curves, training curves, ablation results and misclassified examples.

## Technologies Used

- Python
- TensorFlow and Keras
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- NumPy and Pandas
- Matplotlib and Seaborn
- Google Colab

## How to Run

1. Clone this repository.
2. Open the required notebook in Google Colab.
3. Download the D-Fire dataset from Kaggle.
4. Configure the dataset path according to the notebook.
5. Install the required dependencies.
6. Run the notebook cells in order.

## Key Findings

- The ViT significantly outperforms the CNN baseline.
- The hybrid model achieves 94.19% test accuracy.
- The ablation study shows that the ViT branch accounts for most of the classification performance.
- Removing the CNN branch produces 95.01% accuracy in the recorded experiment.
- The fusion module provides only a marginal improvement over the no-fusion variant.

## Future Work

- Real-time fire and smoke detection.
- Video-based detection and monitoring.
- Lightweight model deployment.
- Evaluation on additional datasets.
- Further model optimization.

## References

1. [D-Fire Dataset – Kaggle](https://www.kaggle.com/datasets/shubhamkarande13/d-fire)
2. [Vision Transformer Paper](https://arxiv.org/abs/2010.11929)
3. [Hugging Face Vision Transformer Documentation](https://huggingface.co/docs/transformers/model_doc/vit)

---

**Project Category:** Deep Learning | Computer Vision | Image Classification

**Environment:** Google Colab
