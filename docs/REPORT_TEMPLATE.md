# Final Report: Water Bottle Fill-Level Classification Using Custom CNNs

## Abstract
Summarize the task, data, methods and measured results. Do not invent metrics.

## 1. Introduction
Explain the three classes and classification objective.

## 2. Dataset and preprocessing
- Kaggle source and download date
- Original class counts and corrupt/duplicate files
- 70/15/15 split counts
- Resize, RGB conversion and normalization
- Leakage prevention and training-only augmentation

## 3. Part A: NumPy CNN components
Explain convolution, ReLU, max pooling, flattening, fully connected layer, softmax and cross-entropy. Include demonstration outputs and tensor/array shapes.

## 4. Part B: PyTorch architectures
Describe the two-block baseline and three-block deeper CNN. Include layer details, trainable parameter counts, initialization, optimizer, learning rate, batch size, epochs, seed and hardware. State explicitly that no pretrained weights were used.

## 5. Results
Include train/validation accuracy and loss curves, test accuracy, confusion matrices, model comparison, learned filters and feature maps. Discuss incorrect predictions.

## 6. Phone-photo experiment
Describe capture device, bottle type, lighting, background and camera angle. Report both models' predictions without retraining and compare with the held-out Kaggle test performance.

## 7. Discussion and limitations
Discuss dataset bias, class imbalance, transparent reflections, bottle shape, lighting, backgrounds, ambiguous fill-level boundaries and generalization.

## 8. Conclusion
Summarize findings and future improvements.

## Appendix
GitHub URL, commands to reproduce and code explanations.
