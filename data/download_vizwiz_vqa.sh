#!/usr/bin/env bash
# EdgeVQA — VizWiz downloader
# Usage:
#   bash data/scripts/download_vizwiz.sh            # downloads Viz-Wiz VQA dataset
RAW_ROOT="data/raw/vizwiz"
mkdir -p "${RAW_ROOT}"
cd "${RAW_ROOT}"

echo "Downloading VizWiz archives into ${RAW_ROOT}"

# train and val images
wget -c https://vizwiz.cs.colorado.edu/VizWiz_final/images/train.zip
wget -c https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip

# Test images
wget -c https://vizwiz.cs.colorado.edu/VizWiz_final/images/test.zip

# Annotations & questions 
wget -c https://vizwiz.cs.colorado.edu/VizWiz_final/vqa_data/Annotations.zip

echo "✅ Downloads finished:"
