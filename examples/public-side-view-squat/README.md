# Public Side-View Squat Example — Wikimedia Commons (CC BY-SA 4.0)

> **Exploratory and educational use only.** These outputs illustrate 2D joint-angle extraction on a publicly available side-view video. They are not clinical validations, medical assessments, or diagnostic tools.

## Dataset Source & License

- **File:** [File:Squat and Frontal Raise.webm](https://commons.wikimedia.org/wiki/File:Squat_and_Frontal_Raise.webm) on Wikimedia Commons
- **Direct source:** https://upload.wikimedia.org/wikipedia/commons/7/7f/Squat_and_Frontal_Raise.webm
- **Author:** Taco fleur (Cavemantraining)
- **License:** [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/)
- **View:** side view (sagittal plane). The person faces left, so the camera-facing side is the person's **left** side. The far (right) side is mostly occluded.
- **Excerpt used here:** the source clip is 28.2 s and also contains an earlier kettlebell hinge/swing. This example uses the later side-view squat segment, from **11.0 s to the end** (17.2 s, 516 frames, 640x480, 30 fps). The excerpt was re-encoded only to keep the file small; the movement itself is unchanged.


- side_view_squat.mp4 (234 KB) is an H.264 excerpt of the Commons .webm, for upload in the Streamlit app (streamlit run web_analyzer2.py).

## Computed Results (MediaPipe Pose, via video_angles.py)

- **Frames processed:** 516 (30 fps, 17.2 s)
- Camera-facing **left knee** detected in all 516 frames; far-side right knee only in a few frames because it is occluded.
- **Deepest squat (minimum left-knee 2D angle):** frame 438 (**14.60 s**)
  - Left knee: **38.48°**
  - Left hip: **49.16°**
- Left knee range: **38.48°** to **172.71°**
- Left hip range: **47.11°** to **179.88°**
- Frame-wise angles and angular velocities (deg/s) are in side_view_squat_angles_and_velocity.csv.

![Annotated deepest side-view squat frame](side_view_squat_deepest_frame.png)

![2D joint angles over time](side_view_squat_angles_over_time.png)
