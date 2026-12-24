# Drone-Assisted Paddy Weed Detection and Spatial Mapping Using ConvNeXt

A deep learning-based approach for segmenting weeds in paddy fields using drone-captured RGB images, ConvNeXt, and GPS-assisted spatial mapping.

## 1. Project Overview

Weeds are a major challenge in paddy cultivation because they compete with rice plants for nutrients, water, sunlight, and growing space.

This project develops a drone-assisted weed segmentation system using a ConvNeXt-based deep learning architecture. The system identifies weed regions from aerial RGB images and generates spatial weed distribution maps using GPS metadata.

The project also evaluates model performance across different geographical regions, acquisition periods, and spatial clusters.

## 2. Objectives

- Develop a ConvNeXt-based semantic segmentation model for paddy weed detection.
- Identify and segment weed regions from drone-captured RGB images.
- Evaluate segmentation performance using Dice Score, IoU, Precision, and Recall.
- Generate GPS-based weed distribution maps.
- Analyze geographical and temporal variations in model performance.
- Identify weed-prone areas through spatial clustering.

## 3. Proposed Methodology

The proposed workflow consists of the following stages:

1. **Data Collection:** Collect drone-captured RGB images of paddy fields along with corresponding weed masks and GPS metadata.
2. **Preprocessing:** Resize images, normalize RGB values, and prepare segmentation masks.
3. **Model Development:** Use a ConvNeXt-based encoder-decoder segmentation architecture.
4. **Model Training:** Train and fine-tune the segmentation model using the training dataset.
5. **Evaluation:** Evaluate the final model on an independent test dataset.
6. **Spatial Mapping:** Combine segmentation predictions with GPS coordinates to visualize weed distribution.
7. **Regional Analysis:** Analyze model performance across geographical regions, acquisition periods, and spatial clusters.

## 4. Model Architecture

The primary segmentation model is based on **ConvNeXt-Tiny**.

The architecture consists of:

- ConvNeXt-Tiny encoder for feature extraction.
- Multi-stage decoder for spatial feature reconstruction.
- Convolutional layers for progressive upsampling.
- Final segmentation layer producing pixel-wise weed predictions.

The model uses ImageNet normalization and a sigmoid activation during prediction.

The final fine-tuned model is evaluated using a threshold of 0.50.

## 5. Dataset Description

The project dataset contains:

| Dataset component | Number of files |
|---|---:|
| RGB images | 734 |
| Weed masks | 734 |
| Training images | 438 |
| Validation images | 148 |
| Test images | 148 |

Additional information includes GPS coordinates, acquisition dates, altitude, camera information, and sensor metadata.

**Note:** The original dataset and trained model checkpoint files are not included in this public repository.

## 6. Experimental Results

The final fine-tuned ConvNeXt model was evaluated on 148 independent test images.

| Evaluation metric | Result |
|---|---:|
| Dice Score | 89.88% |
| IoU | 81.62% |
| Precision | 89.45% |
| Recall | 90.31% |
| Actual weed coverage | 33.59% |
| Predicted weed coverage | 33.91% |

These results represent pooled test-set metrics.

## 7. GPS-Based Spatial Mapping

GPS information associated with drone images is used to map predicted weed coverage across the paddy field.

Spatial analysis includes:

- GPS-based weed prediction mapping.
- DBSCAN-based spatial clustering.
- Identification of geographical weed distribution zones.
- Comparison of ConvNeXt and U-Net predictions.
- Visualization of regional weed coverage.

The spatial clustering analysis identified five geographical clusters across the dataset, along with eight unassigned noise observations.

## 8. Regional Performance Analysis

The model was further evaluated across geographical regions and acquisition periods.

### Geographical performance

| Region | Test images | Dice Score |
|---|---:|---:|
| Northeast | 45 | 90.92% |
| Southwest | 102 | 79.60% |

### Acquisition-period performance

| Acquisition period | Test images | Dice Score |
|---|---:|---:|
| June 2024 | 96 | 80.49% |
| September 2024 | 6 | 65.42% |
| January 2025 | 46 | 90.98% |

The results indicate differences in segmentation performance across the evaluated groups.

Geographical region and acquisition period are confounded in this dataset, so their individual effects cannot be separated conclusively.

## 9. Repository Structure

```text
Drone-Assisted-Paddy-Weed-Detection/
│
├── Regional_Performance_Analysis/
│   └── Charts/
│       ├── cluster_dice.png
│       ├── date_dice_iou.png
│       ├── regional_dice_iou.png
│       └── regional_precision_recall.png
│
├── convnext_model.py
├── unet_model.py
├── train_convnext_v2.py
├── finetune_convnext.py
├── evaluate_test.py
├── evaluate_validation.py
├── evaluate_train.py
├── evaluate_full_validation.py
├── compare_convnext_test.py
├── generate_convnext_gps_maps.py
├── generate_convnext_gps_predictions.py
├── generate_convnext_zone_maps.py
├── analyze_test_performance_by_region.py
├── visualize_regional_analysis.py
├── plot_regional_analysis.py
├── generate_model_agreement_map.py
├── generate_field_agreement_maps.py
├── .gitignore
└── README.md
```

Additional Python scripts for dataset inspection, model evaluation, visualization, and spatial analysis are also included.

## 10. Technologies Used

- Python
- PyTorch
- Torchvision
- ConvNeXt-Tiny
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- GPS-based spatial analysis
- DBSCAN clustering

## 11. Limitations

- Model performance depends on image quality, lighting, and weed appearance.
- The original dataset is not publicly included in this repository.
- Trained model checkpoints are excluded because of their large file size.
- Regional and temporal performance comparisons are affected by the distribution of acquisition dates across geographical regions.
- Further validation using independent paddy field datasets is required to assess generalization.

## 12. Future Scope

- Integrate multispectral imagery for improved weed identification.
- Explore real-time drone-based weed segmentation.
- Improve performance on low-contrast and sparse weed regions.
- Expand spatial analysis using additional geographical datasets.
- Develop precision weed management and targeted spraying support.

## 13. Author

**Project:** Drone-Assisted Paddy Weed Detection and Spatial Mapping Using ConvNeXt

**Domain:** Artificial Intelligence and Data Science

**Repository:** [GitHub Project Repository](https://github.com/abishek123940/Drone-Assisted-Paddy-Weed-Detection)

---

*This project explores the application of deep learning and geospatial analysis for precision agriculture and intelligent weed management.*