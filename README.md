# web_joint_analyzer — Joint Motion Analyzer

**Real-time joint angle and angular-velocity analysis** from video or images using **MediaPipe Pose** and **Streamlit**.

For rehabilitation, sports technique review, education and biomechanics research — measure instead of guessing from video alone.

## Features

- Video and single-image pose analysis
- Joints: shoulders, elbows, hips, knees, wrists, ankles (L/R)
- Frame-wise angles & angular velocities, Plotly charts, CSV export, optional annotated video
- Entry point: `web_analyzer2.py`

## Requirements

- Python 3.8+
- See `requirements.txt` (streamlit, opencv-python-headless, mediapipe, numpy, pandas, plotly, Pillow, protobuf)

## Install & quick start

```bash
git clone https://github.com/biokineticum/web_joint_analyzer.git
cd web_joint_analyzer
pip install -r requirements.txt
streamlit run web_analyzer2.py
```

Open http://localhost:8501 — choose video or image mode, select joints, upload media, start analysis.

## License

See `license.txt` (proprietary terms; personal/research use described there). Commercial use: biokineticum@proton.me

---

## Author

**Dariusz Mosler** (Biokineticum) — physiotherapy, biomechanics, sports science  
🌐 [biokineticum.com](https://biokineticum.com) · 📰 [Substack](https://biokineticum.substack.com) · 𝕏 [@Biokineticum](https://x.com/Biokineticum)

