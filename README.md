# Robust Brain Tumor Detection Using ResNet50 and Grad-CAM

## Project Overview
This project focuses on detecting and classifying brain tumors from MRI images using Deep Learning and Transfer Learning techniques.

The system uses the ResNet50 architecture for image classification and Grad-CAM for visualizing the important regions that influence the model's predictions.

## Objectives
- Detect brain tumors from MRI images.
- Classify MRI images into four categories.
- Apply transfer learning using ResNet50.
- Visualize model predictions using Grad-CAM.
- Evaluate model performance using graphs and a confusion matrix.

## Technologies Used
- Python
- Deep Learning
- ResNet50
- TensorFlow / Keras or PyTorch (use the framework actually used in your code)
- HTML
- CSS
- Flask (if used in your website)

## Tumor Classification
The model supports four classes:
1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary Tumor

## Project Modules
1. Image Preprocessing
2. Transfer Learning
3. Tumor Classification
4. Model Evaluation
5. Grad-CAM Visualization
6. Web Application

## Project Structure
- `app.py` – Web application
- `train.py` – Model training
- `preprocessing.py` – Image preprocessing
- `gradcam.py` – Grad-CAM visualization
- `evaluation.py` – Model evaluation
- `training_graph.py` – Training graph generation
- `templates/` – HTML files
- `static/` – CSS and visualization outputs

## How to Run
1. Clone this repository.
2. Install the required Python packages.
3. Download or place the trained model in the appropriate location.
4. Configure the dataset path if training is required.
5. Run the web application using:

```bash
python app.py
```
6. Open the local URL displayed in the terminal.

## Note
The MRI dataset and trained model files are not included in this repository due to their large file size. They must be obtained and configured separately.

## Future Enhancements
- Improve classification performance.
- Enhance model explainability.
- Deploy the application on a suitable hosting platform.

## Author
Harini K

B.Tech Information Technology
