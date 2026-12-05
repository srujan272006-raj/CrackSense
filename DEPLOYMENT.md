# CrackSense — GitHub & Streamlit Community Cloud Deployment Guide

## 1. Repository Setup (Local -> GitHub)
- `.gitignore` excludes all `.pth` checkpoints, `SDNET2018.zip`, `datasets/*.json`, `.venv/`, `outputs/`, and `.streamlit/secrets.toml`.
- Keep all files under `assets/samples/` tracked so built-in demo images work on Streamlit Community Cloud.

## 2. Host Checkpoints on GitHub Releases
`models/resnet50_best.pth` is 269.51 MB (above GitHub's 100 MB push limit). Upload the three exact checkpoint files as **Release Assets** on a GitHub Release (e.g., tag `v1.0-models`):
- `models/resnet50_best.pth`
- `models/mobilenetv2_best.pth`
- `models/efficientnet_b0_best.pth`

## 3. Deploy on Streamlit Community Cloud
1. Connect your GitHub repository on [share.streamlit.io](https://share.streamlit.io).
2. Set:
   - **Main file path:** `webapp/app.py`
   - **Python version:** `3.12`
3. Open **Advanced settings -> Secrets** and paste:
   ```toml
   CRACKSENSE_RELEASE_BASE_URL = "https://github.com/<YOUR_USERNAME>/<YOUR_REPO>/releases/download/v1.0-models"
   CRACKSENSE_MAX_CACHED_MODELS = "1"
   ```
4. Deploy. Missing `.pth` files are downloaded automatically on first model selection without modifying or overwriting local checkpoints.
