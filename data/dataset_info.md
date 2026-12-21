# Dataset information

Approved source: https://www.kaggle.com/datasets/chethuhn/water-bottle-dataset

Expected labels:
1. Half Water Level
2. Full Water Level
3. Overflowing

After downloading, record the date, exact archive/folder structure, original number of images per class, corrupt or duplicate files removed, and final train/validation/test counts here. The dataset itself is excluded from GitHub; download it from the source above and follow the instructions in the root README.

The Kaggle-linked dataset listing uses folder labels such as `Full Water level`, `Half water level`, and `Overflowing`. The current folder-name normalization and aliases in `src/dataset.py` support these spellings. If your downloaded archive has a different layout, inspect it and add the exact folder alias before preparing the split.
