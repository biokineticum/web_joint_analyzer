# Public Video Example — Wikimedia Commons Squat (CC BY 3.0)

> **Exploratory and educational use only.** These outputs illustrate measurement extraction and descriptive summaries on publicly available datasets. They are not clinical validations, medical assessments, or diagnostic tools.

## Dataset Source & License

- **File:** [`File:Squat - exercise demonstration video.webm`](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm) on Wikimedia Commons
- **Author:** FitnessScape
- **License:** [Creative Commons Attribution 3.0 Unported (CC BY 3.0)](https://creativecommons.org/licenses/by/3.0)
- **Video properties:** 1280 × 720 px, 30.0 fps, 213 frames (7.1 s)
- `wikimedia_squat.mp4` (571 KB) is a direct H.264 `.mp4` transcode of the original `.webm` for drag-and-drop upload in the Streamlit app (`streamlit run web_analyzer2.py`).

## Computed Results (MediaPipe Pose)

- **Frames processed:** 213 (30.0 fps, 7.1 s)
- **Deepest squat (minimum right knee 2D angle):** frame 70 (**2.333 s**)
  - Right knee: **46.60°** min → **179.99°** max
  - Left knee: **71.99°** min → **177.29°** max
  - Right hip: **40.15°** min → **171.35°** max
- Frame-wise angles and angular velocities (`deg/s`) are in `wikimedia_squat_angles_and_velocity.csv`.

![Annotated Deepest Squat Frame](wikimedia_squat_deepest_frame.png)

![2D Joint Angles Over Time](wikimedia_squat_angles_over_time.png)
