# EchoSync demo interface

A local web interface for the final Sync model. Give it an apical four-chamber echo video and it returns the predicted
ejection fraction. It also shows which frames and which pixels drove that prediction.

The echo video is the main element of the page. The pixel-attribution heat map (inferno colour scale) sits on top of
the video. Underneath is the frame-attribution timeline, with dashed markers at each learned cardiac-clock period.

**Start:** double-click `start_echosync.bat`, or run
`E:\echo_project\venv\Scripts\python.exe app\server.py` and open http://127.0.0.1:8765.
Add `?demo=ex1` to the URL to run validation example 1 as soon as the page loads.

**What runs.** The pipeline is the paper's evaluation pipeline, unchanged:
- the frozen PanEcho encoder (four streams per frame);
- four clips of 32 frames at stride 2;
- the final Sync model, all 10 seeds (R20-last, end-of-training EMA weights).

The reported EF is the mean over the 10 seeds and 4 clips; the spread across seeds is shown next to it.
`selftest.py` checks the live pipeline against the training feature cache. On the two examples, the EF matched to
within 0.002 points and the features to within 0.1%.

**Explanations.** Both use seed 0, clip 1 (the method used for the paper figures):
- frame attribution: |gradient × input| per frame;
- pixel attribution: the gradient taken through the frozen encoder.

The clock markers and the clock phase use the model's learned period. That period is a single value learned for all
patients, not this patient's heart rate.

**Data.**
- The server binds to 127.0.0.1 only.
- Uploads are saved to a temporary file on E:, decoded, then deleted.
- Results are kept in memory only.
- The built-in examples are the two validation videos already approved for the report and slides.

This is a research prototype, not a medical device. The model's official test MAE is 4.00 EF points.
