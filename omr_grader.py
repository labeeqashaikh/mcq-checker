"""
omr_grader.py
Core computer-vision logic for reading a bubble-sheet MCQ answer sheet
from a phone-camera photo and turning it into a list of answers.

Works best on sheets that:
- have a clear rectangular border around the answer-grid area
- have solid, dark-filled bubbles for marked answers
- are photographed with reasonably even lighting

This is a lightweight/adaptable version of the classic OpenCV
"bubble sheet scanner" approach.
"""

import cv2
import numpy as np
import imutils
from imutils.perspective import four_point_transform
from imutils import contours as imcontours


def _find_document(image):
    """Find the largest 4-point contour (the answer sheet) and warp it flat."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)

    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

    doc_cnt = None
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            doc_cnt = approx
            break

    if doc_cnt is None:
        # fall back to using the whole image (assume it's already cropped)
        return image, gray

    warped_color = four_point_transform(image, doc_cnt.reshape(4, 2))
    warped_gray = four_point_transform(gray, doc_cnt.reshape(4, 2))
    return warped_color, warped_gray


def _find_bubbles(thresh):
    """Find circular/oval bubble contours in a thresholded image."""
    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    bubble_cnts = []
    for c in cnts:
        (x, y, w, h) = cv2.boundingRect(c)
        ar = w / float(h) if h else 0
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        circularity = (4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0
        # tune these thresholds if your bubbles are bigger/smaller.
        # circularity filters out text/letters, which are rarely round.
        if w >= 18 and h >= 18 and 0.8 <= ar <= 1.2 and area > 180 and circularity > 0.55:
            bubble_cnts.append(c)
    return bubble_cnts


def read_answers(image_bytes, num_questions, num_choices=4):
    """
    Given raw image bytes of a photographed bubble sheet, return a dict:
        {1: 'A', 2: 'C', ...}
    Questions with no clear mark are returned as None.
    Questions with more than one bubble filled are returned as 'MULTI'.
    """
    file_bytes = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image")

    image = imutils.resize(image, width=1000)
    warped_color, warped_gray = _find_document(image)

    thresh = cv2.threshold(warped_gray, 0, 255,
                            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    # The perspective warp can leave a razor-thin artifact frame around the
    # edges (from border padding), which falsely connects every bubble into
    # one giant contour. Blank out a small margin to remove it.
    margin = max(3, min(thresh.shape) // 100)
    thresh[:margin, :] = 0
    thresh[-margin:, :] = 0
    thresh[:, :margin] = 0
    thresh[:, -margin:] = 0

    bubble_cnts = _find_bubbles(thresh)

    if len(bubble_cnts) < num_questions * num_choices * 0.5:
        raise ValueError(
            f"Only found {len(bubble_cnts)} bubbles, expected ~{num_questions * num_choices}. "
            "Try a clearer / better-lit photo, or crop closer to the answer grid."
        )

    # sort top-to-bottom, then chunk into rows of `num_choices`
    bubble_cnts = imcontours.sort_contours(bubble_cnts, method="top-to-bottom")[0]

    answers = {}
    choice_letters = [chr(65 + i) for i in range(num_choices)]  # A, B, C, D...

    rows = [bubble_cnts[i:i + num_choices] for i in range(0, len(bubble_cnts), num_choices)]

    for q_index, row in enumerate(rows[:num_questions], start=1):
        row_sorted = imcontours.sort_contours(row, method="left-to-right")[0]

        filled_counts = []
        for c in row_sorted:
            mask = np.zeros(thresh.shape, dtype="uint8")
            cv2.drawContours(mask, [c], -1, 255, -1)
            mask = cv2.bitwise_and(thresh, thresh, mask=mask)
            filled_counts.append(cv2.countNonZero(mask))

        if not filled_counts or max(filled_counts) < 150:
            answers[q_index] = None  # left blank
            continue

        sorted_counts = sorted(filled_counts, reverse=True)
        if len(sorted_counts) > 1 and sorted_counts[0] - sorted_counts[1] < 80:
            answers[q_index] = "MULTI"  # ambiguous / double-marked
            continue

        best_idx = int(np.argmax(filled_counts))
        answers[q_index] = choice_letters[best_idx]

    return answers


def generate_template(num_questions, num_choices, course_name="", section_name=""):
    """
    Generate a printable bubble-sheet image matching the exact layout this
    scanner expects: bordered grid, one row per question, evenly spaced
    circles left-to-right for each choice. Returns PNG bytes.
    """
    row_h = 55
    top_margin = 165
    bottom_margin = 40
    width = 650
    height = top_margin + num_questions * row_h + bottom_margin

    img = np.full((height, width, 3), 255, dtype=np.uint8)

    cv2.rectangle(img, (15, 15), (width - 15, height - 15), (0, 0, 0), 3)

    header = "MCQ ANSWER SHEET"
    if course_name:
        header += f" - {course_name}"
        if section_name:
            header += f" ({section_name})"
    cv2.putText(img, header, (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    cv2.putText(img, "Student Name: __________________________   Set: _____",
                (40, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.putText(img, "Fill each bubble completely with a dark pen or pencil.",
                (40, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1)

    start_x = 90
    col_w = 55
    radius = 14
    letters = [chr(65 + i) for i in range(num_choices)]

    header_y = top_margin - 25
    for c, letter in enumerate(letters):
        x = start_x + c * col_w
        cv2.putText(img, letter, (x - 7, header_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    for q in range(num_questions):
        y = top_margin + q * row_h + 20
        cv2.putText(img, str(q + 1), (35, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        for c in range(num_choices):
            x = start_x + c * col_w
            cv2.circle(img, (x, y), radius, (0, 0, 0), 2)

    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def grade(student_answers, answer_key):
    """
    Compare a student's answers dict against the answer key dict.
    Returns (score, total, per_question_results)
    per_question_results: {q: {'correct': 'A', 'given': 'B', 'is_correct': False}}
    """
    total = len(answer_key)
    score = 0
    details = {}
    for q, correct in answer_key.items():
        given = student_answers.get(q)
        is_correct = (given == correct)
        if is_correct:
            score += 1
        details[q] = {"correct": correct, "given": given, "is_correct": is_correct}
    return score, total, details
