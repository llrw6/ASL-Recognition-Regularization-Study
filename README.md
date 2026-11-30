# ASL Recognition – CNN Regularization Study

## 1. Project Overview

This project investigates the effectiveness of different regularization techniques in reducing overfitting and improving American Sign Language (ASL) recognition using Convolutional Neural Networks (CNNs).

The experiments use a limited training subset of 1,500 images covering 24 ASL alphabet classes. The project also includes a real-time webcam application for practical sign language recognition.

## 2. Project Objectives

- Investigate overfitting in CNN models.
- Compare different regularization techniques.
- Evaluate model performance and stability across five random seeds.
- Compare the experimental models with an adapted published baseline.
- Analyze statistical significance and generalization gaps.
- Demonstrate real-time ASL recognition using a webcam.

## 3. Models and Techniques

- Baseline CNN
- L2 Regularization
- Dropout
- Early Stopping
- Data Augmentation
- Batch Normalization
- Adapted Published Baseline (PSO-CNN-I)

## 4. Dataset

The project uses the Sign Language MNIST dataset, containing grayscale images representing 24 static ASL alphabet classes, excluding J and Z.

- Image dimensions: 28 × 28 pixels
- Training subset: 1,500 images
- Validation dataset: 5,491 images
- Test dataset: 7,172 images

Dataset link:

https://www.kaggle.com/datasets/datamunge/sign-language-mnist

## 5. Experimental Results

### Five-Seed Model Comparison

| Model | Mean Validation Accuracy |
|---|---:|
| Baseline CNN | 88.35% |
| L2 Regularization | 84.27% |
| Dropout | 89.47% |
| Early Stopping | 88.29% |
| Data Augmentation | 77.38% |
| Batch Normalization | **94.73%** |
| Published Baseline | 90.57% |

Batch Normalization achieved the highest observed mean validation accuracy across five random seeds.

Dropout achieved the highest mean validation accuracy among the four required regularization techniques.

### Final Model Performance

| Metric | Result |
|---|---:|
| Selected Model | Batch Normalization |
| Selected Seed | 42 |
| Training Accuracy | 100.00% |
| Validation Accuracy | 95.28% |
| Test Accuracy | 84.70% |
| Macro Precision | 0.84 |
| Macro Recall | 0.85 |
| Macro F1-score | 0.83 |

## 6. Repository Structure

- **Notebook (.ipynb):** Complete experimental implementation, training, evaluation, and outputs.
- **requirements.txt:** Recorded experimental library versions.
- **results/:** Experimental results and statistical analysis.
- **results/figures/:** Training curves, confusion matrix, and performance visualizations.
- **figure_b1.py:** Standalone script for regenerating Figure B1 using the saved five-seed experimental results and 95% confidence intervals.
- **Demo/:** Real-time ASL recognition application and supporting files.
- **README.md:** Project documentation and execution instructions.

## 7. How to Run the Experiments

1. Download or clone this repository.
2. Open the notebook in Google Colab.
3. Download the dataset from the provided Kaggle link.
4. Upload the dataset as `archive.zip`.
5. Select a GPU runtime using Runtime > Change runtime type > T4 GPU.
6. Run all notebook cells sequentially.
7. Experimental results and figures will be generated during execution.

The complete execution may take several hours depending on the available hardware.

The original experimental outputs are included in the notebook and the results directory.

### Regenerating Figure B1

Figure B1 presents the five-seed validation accuracy comparison across all experimental models, including individual seed results, mean accuracy, and 95% confidence intervals.

The standalone script allows the figure to be regenerated without retraining the models.

Open a terminal in the root directory of the repository.

Install the required libraries if they are not already installed:

`python -m pip install numpy pandas matplotlib scipy`

Run:

`python figure_b1.py`

The script reads the experimental results from:

`results/seed_comparison.csv`

The generated figure is saved as:

`figure_b1.png`

Alternatively, specify the input and output paths explicitly:

`python figure_b1.py results/seed_comparison.csv results/figures/figure_b1.png`

## 8. Real-Time Sign Language Recognition Demo

The project includes an interactive webcam application that recognizes static American Sign Language alphabet gestures using a trained CNN.

The application combines hand detection, image preprocessing, and deep learning classification to provide real-time predictions.

### Demo Features

- Real-time webcam input.
- Hand detection using MediaPipe.
- Hand cropping and segmentation.
- Image preprocessing and resizing.
- Real-time ASL letter prediction.
- Prediction confidence and temporal smoothing.
- Multiple preprocessing modes.
- Hand orientation correction.
- Webcam sample recording for optional fine-tuning.

### Demo Files

| File | Description |
|---|---|
| demo.py | Main real-time webcam recognition application |
| finetune.py | Optional model fine-tuning |
| test_saved_model.py | Saved model testing script |
| hand_landmarker.task | MediaPipe hand detection model |
| sign_language_model.keras | Trained CNN used by the demo |

### How to Run the Demo

**Step 1: Download the Repository**

Download or clone this repository to your local computer.

**Step 2: Open the Demo Folder**

Open the `Demo` folder and launch a terminal inside it.

**Step 3: Install the Required Libraries**

Run the following commands individually:

`python -m pip install opencv-python`

`python -m pip install tensorflow`

`python -m pip install mediapipe`

For optional fine-tuning and model testing, additional dependencies may be required:

`python -m pip install numpy pandas scikit-learn`

**Step 4: Run the Application**

`python demo.py`

**Step 5: Use the Webcam**

- Allow webcam access.
- Position your hand in front of the camera.
- Perform static ASL alphabet gestures.
- Observe the predicted letter and confidence score.

### Keyboard Controls

| Key | Function |
|---|---|
| 1 / 2 / 3 | Change preprocessing mode |
| M | Toggle hand orientation |
| S | Save preview |
| R | Activate recording mode |
| Q | Quit application |

### Demo Notes

- A working webcam and a compatible Python environment are required.
- The trained CNN and MediaPipe hand detection model are included in the Demo folder.
- Webcam performance may vary depending on lighting, background, hand orientation, and camera quality.
- The demonstration uses a model checkpoint from an earlier stage of project development and is separate from the final experimental checkpoint reported in the research results.

## 9. Research and Reproducibility

The experimental implementation includes:

- Five fixed random seeds: 42, 123, 456, 789, and 2026.
- Fixed dataset partitions.
- Separate hyperparameter tuning for the adapted published baseline.
- Mean validation accuracy and sample standard deviation.
- 95% confidence intervals.
- Paired statistical comparisons.
- Analysis of statistically significant and inconclusive differences.
- Training and validation curves for repeated experiments.
- Generalization gap analysis.
- Exported CSV results and figures.
- Recorded experimental library versions in `requirements.txt`.
- A standalone Figure B1 generation script with documented execution commands.

### Saved Experimental Results

The results directory contains:

- `seed_comparison.csv`
- `confidence_intervals.csv`
- `statistical_comparison.csv`
- `generalization_gaps.csv`
- `published_baseline_tuning.csv`
- `figures/`

The notebook contains the implementation used to generate these experimental results.

The `figure_b1.py` script uses the saved seed comparison results to regenerate Figure B1 independently of model training.

Exact reproducibility may depend on hardware, software versions, and runtime compatibility.

## 10. Published Baseline Reference

Fregoso et al. (2021). Optimization of Convolutional Neural Networks Architectures Using PSO for Sign Language Recognition.

https://doi.org/10.3390/axioms10030139

The published architecture and training budget were adapted for this study. Its hyperparameters were evaluated using a separate search grid.

## 11. Limitations

- Limited training dataset size.
- Specific regularization configurations.
- Additional parameters introduced by Batch Normalization.
- Adaptation of the published baseline architecture.
- Dataset-exhaustion warning during published baseline training.
- Differences between validation and test performance.
- Previous evaluation of the test dataset during project development.
- Differences between dataset images and real-world webcam images.
- Sensitivity to lighting, hand orientation, and camera conditions.

## 12. Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- MediaPipe
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Google Colab
- GitHub

## 13. Academic Project

**Course:** BAI301 – Deep and Reinforcement Learning

**Program:** Bachelor of Science in Artificial Intelligence

**University:** Ajman University

**Project:** ASL Recognition – CNN Regularization Study
