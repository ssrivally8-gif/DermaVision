# DermaVision
An Intelligent Skin Cancer Classification Framework Using Cuckoo Search Optimization and Deep Learning

Streamlit coursework demo. Choose an included dermoscopy sample to explore model confidence, five-view agreement and Grad-CAM. For educational use only. Do not upload personal photos or identifiable health data. Uploads are processed on the server. This application cannot diagnose or rule out any condition.

The optimized model classified 1,131 of 1,489 held-out images correctly (75.96%). Melanoma recall was 67/159 (42.14%). Among 928 accepted cases, 839 were correct (90.41%). Both search objectives selected the same settings. These results come from one lesion-level split without external validation.

Run with Python 3.12, pip install -r requirements.txt and python -m streamlit run app.py. This repository includes inference weights and evaluation outputs for the demo.

Dataset and unchanged sample JPEGs (renamed with ISIC IDs) from [HAM10000, Philipp Tschandl, 2018](https://doi.org/10.7910/DVN/DBW86T), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The app generates transformed views locally on the server. [Dataset paper](https://doi.org/10.1038/sdata.2018.161) · [Base paper](https://doi.org/10.3390/app13053248) · [MobileNetV2](https://keras.io/api/applications/mobilenet/).
