
# Traffic Density Meter

## Project Overview
Traffic Density Meter is a Digital Image Processing project that analyzes traffic videos to estimate traffic density in different road lanes.

The system aims to use the estimated traffic density to suggest suitable green-light durations for traffic management.

## Project Objectives
- Process traffic video input.
- Extract and preprocess video frames.
- Analyze traffic density in different lanes.
- Estimate traffic congestion levels.
- Suggest suitable traffic light durations.

## Dataset
The project uses traffic video data from the Bellevue Traffic Video Dataset.

## Preprocessing Pipeline
The preprocessing stage includes:

1. Video Loading using OpenCV.
2. Frame Sampling: Extracting every 5th frame.
3. Resizing frames to 960 × 540.
4. Grayscale Conversion.
5. Gaussian Blur using a 5 × 5 kernel.
6. Saving processed frames as JPG images.

## Project Structure

```text
Traffic-Density-Meter/
├── notebooks/
│   └── preprocessing.ipynb
├── src/
│   └── preprocessing.py
├── requirements.txt
└── README.md
```

## Technologies Used
- Python
- OpenCV
- NumPy
- Google Colab
- GitHub

## Dataset and Processed Frames

All input videos and processed frames are stored on Google Drive.
https://drive.google.com/drive/folders/1UnqJpIFowRdt2jQ5jo4NcYuTyyZlw37Q?usp=sharing 

