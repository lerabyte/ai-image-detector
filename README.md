# CIFAKE AI-Generated Image Detector

This project trains a convolutional neural network to classify images as real or AI-generated using the CIFAKE dataset.

## Results

- Test accuracy: **87.95%**
- ROC-AUC: **0.9750**
- AI-image precision: **81.70%**
- AI-image recall: **97.83%**
- AI-image F1 score: **89.04%**
- AI-generated images detected: **9,783 out of 10,000**
- AI-generated images missed: **217**
- Real images incorrectly flagged as AI-generated: **2,192**

## Dataset

CIFAKE contains 120,000 images:

- 60,000 real images
- 60,000 AI-generated images
- 100,000 original training images
- 20,000 test images

Download it from:

https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

After downloading the dataset, rename it `cifake.zip` and place it beside the notebook. The notebook extracts and loads it automatically.

The dataset is intentionally excluded from this repository.

## Model architecture

The model includes:

- Light data augmentation
- Pixel normalization
- Convolutional layers with 32, 64, and 128 filters
- Max-pooling layers
- Global average pooling
- Dropout
- A sigmoid output layer

The model has 93,377 trainable parameters.

## Run the project

1. Install the required packages:

   ```bash
   py -m pip install -r requirements.txt
   ```

2. Download CIFAKE using the link above.
3. Rename the download `cifake.zip`.
4. Put `cifake.zip` in the repository folder.
5. Open `cifake_ai_image_detector.ipynb` in Jupyter.
6. Run its single code cell.

The notebook saves the trained model locally as `cifake_detector.keras`.

## Important limitation

The model was trained on the specific real and synthetic images in CIFAKE. Its performance on phone photographs and images produced by newer generators may differ from its test-set performance.
