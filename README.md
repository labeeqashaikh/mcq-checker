# MCQ Checker

A small Flask web app for teachers to scan bubble-sheet MCQ answer sheets
(photographed with a phone) and auto-grade them against an answer key,
organized by course and section.

## Setup (VS Code / terminal)

```bash
cd mcq_checker
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

## How to use

1. **Create a course/section** on the home page (set number of questions
   and choices per question, e.g. 20 questions, 4 choices).
2. **Upload a photo of the correctly-filled answer key** for that test.
   If you use shuffled question sets (Set A/B/C), give each a name and
   upload a key photo per set.
3. **Upload student sheet photos** (you can add several at once, with
   optional student names) and click "Grade All".
4. View each student's score and per-question breakdown, or **export all
   results to CSV** for your gradebook.

## Notes on the scanning logic (`omr_grader.py`)

- It expects a clear rectangular border around the bubble-grid area of the
  sheet (so it can auto-crop/straighten the photo), and solid dark-filled
  circles for marks.
- Bubbles are detected by contour shape/size — tune the thresholds near
  the top of `_find_bubbles()` if your printed bubbles are a different
  size, or `_find_document()` if your sheet's border isn't being detected.
- Ambiguous double-marks are flagged as `"MULTI"` and blank answers as
  `None`, both counted as incorrect but visible in the per-question detail
  view so you can manually check them.
- This is a starting point, not a commercial-grade OMR engine — real-world
  bubble sheets vary a lot, so expect to tune it to whatever sheet
  template you print for your class.

## Project structure

```
mcq_checker/
├── app.py            # Flask routes + SQLite storage (courses, keys, results)
├── omr_grader.py      # OpenCV bubble-sheet reading + grading logic
├── requirements.txt
├── templates/          # HTML pages
├── static/style.css
├── data/mcq.db          # created automatically on first run
└── uploads/
```
