import os
import sqlite3
import json
import csv
import io
from datetime import datetime

from flask import (Flask, render_template, request, redirect, url_for,
                    flash, Response, jsonify)

from omr_grader import read_answers, grade, generate_template

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "data", "mcq.db")
UPLOAD_DIR = os.path.join(APP_DIR, "uploads")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "dev-secret-key"  # change this before real deployment


# ---------- Database helpers ----------

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS courses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        section TEXT NOT NULL,
        num_questions INTEGER NOT NULL,
        num_choices INTEGER NOT NULL DEFAULT 4,
        created_at TEXT
    );
    CREATE TABLE IF NOT EXISTS answer_keys (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        course_id INTEGER NOT NULL,
        set_name TEXT NOT NULL DEFAULT 'A',
        answers_json TEXT NOT NULL,
        created_at TEXT,
        FOREIGN KEY(course_id) REFERENCES courses(id)
    );
    CREATE TABLE IF NOT EXISTS results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        course_id INTEGER NOT NULL,
        student_name TEXT NOT NULL,
        set_name TEXT NOT NULL DEFAULT 'A',
        score INTEGER NOT NULL,
        total INTEGER NOT NULL,
        details_json TEXT NOT NULL,
        created_at TEXT,
        FOREIGN KEY(course_id) REFERENCES courses(id)
    );
    """)
    conn.commit()
    conn.close()


# ---------- Routes ----------

@app.route("/")
def index():
    conn = get_db()
    courses = conn.execute("SELECT * FROM courses ORDER BY created_at DESC").fetchall()
    conn.close()
    return render_template("index.html", courses=courses)


@app.route("/course/new", methods=["POST"])
def new_course():
    name = request.form["name"].strip()
    section = request.form["section"].strip()
    num_questions = int(request.form["num_questions"])
    num_choices = int(request.form.get("num_choices", 4))

    conn = get_db()
    conn.execute(
        "INSERT INTO courses (name, section, num_questions, num_choices, created_at) VALUES (?,?,?,?,?)",
        (name, section, num_questions, num_choices, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()
    flash(f"Created {name} - {section}")
    return redirect(url_for("index"))


@app.route("/course/<int:course_id>")
def course_detail(course_id):
    conn = get_db()
    course = conn.execute("SELECT * FROM courses WHERE id=?", (course_id,)).fetchone()
    keys = conn.execute("SELECT * FROM answer_keys WHERE course_id=?", (course_id,)).fetchall()
    results = conn.execute(
        "SELECT * FROM results WHERE course_id=? ORDER BY created_at DESC", (course_id,)
    ).fetchall()
    conn.close()
    return render_template("course.html", course=course, keys=keys, results=results)


@app.route("/course/<int:course_id>/upload_key", methods=["POST"])
def upload_key(course_id):
    conn = get_db()
    course = conn.execute("SELECT * FROM courses WHERE id=?", (course_id,)).fetchone()

    set_name = request.form.get("set_name", "A").strip() or "A"
    file = request.files.get("key_image")

    if not file or file.filename == "":
        flash("Please choose an image of the answer key.")
        return redirect(url_for("course_detail", course_id=course_id))

    try:
        answers = read_answers(file.read(), course["num_questions"], course["num_choices"])
    except ValueError as e:
        flash(f"Could not read answer key: {e}")
        return redirect(url_for("course_detail", course_id=course_id))

    conn.execute(
        "INSERT INTO answer_keys (course_id, set_name, answers_json, created_at) VALUES (?,?,?,?)",
        (course_id, set_name, json.dumps(answers), datetime.now().isoformat())
    )
    conn.commit()
    conn.close()
    flash(f"Answer key '{set_name}' saved ({sum(1 for v in answers.values() if v)} answers detected).")
    return redirect(url_for("course_detail", course_id=course_id))


@app.route("/course/<int:course_id>/set_key_manual", methods=["POST"])
def set_key_manual(course_id):
    conn = get_db()
    course = conn.execute("SELECT * FROM courses WHERE id=?", (course_id,)).fetchone()

    set_name = request.form.get("set_name_manual", "A").strip() or "A"
    num_choices = course["num_choices"]
    valid_letters = set(chr(65 + i) for i in range(num_choices))

    answers = {}
    errors = []
    for q in range(1, course["num_questions"] + 1):
        raw = request.form.get(f"q{q}", "").strip().upper()
        if raw == "":
            errors.append(f"Q{q} is blank")
        elif raw not in valid_letters:
            errors.append(f"Q{q} has invalid answer '{raw}'")
        else:
            answers[q] = raw

    if errors:
        flash("Fix these and try again: " + "; ".join(errors[:5]) +
              (" ..." if len(errors) > 5 else ""))
        return redirect(url_for("course_detail", course_id=course_id))

    conn.execute(
        "INSERT INTO answer_keys (course_id, set_name, answers_json, created_at) VALUES (?,?,?,?)",
        (course_id, set_name, json.dumps(answers), datetime.now().isoformat())
    )
    conn.commit()
    conn.close()
    flash(f"Answer key '{set_name}' saved ({len(answers)} answers entered manually).")
    return redirect(url_for("course_detail", course_id=course_id))


@app.route("/course/<int:course_id>/grade_students", methods=["POST"])
def grade_students(course_id):
    conn = get_db()
    course = conn.execute("SELECT * FROM courses WHERE id=?", (course_id,)).fetchone()
    set_name = request.form.get("set_name", "A").strip() or "A"

    key_row = conn.execute(
        "SELECT * FROM answer_keys WHERE course_id=? AND set_name=? ORDER BY created_at DESC LIMIT 1",
        (course_id, set_name)
    ).fetchone()

    if key_row is None:
        flash(f"No answer key found for set '{set_name}'. Upload one first.")
        return redirect(url_for("course_detail", course_id=course_id))

    answer_key = {int(k): v for k, v in json.loads(key_row["answers_json"]).items()}

    names = request.form.getlist("student_name")
    files = request.files.getlist("student_image")

    if not files:
        flash("Please choose at least one student sheet photo.")
        return redirect(url_for("course_detail", course_id=course_id))

    saved = 0
    for i, file in enumerate(files):
        if file.filename == "":
            continue
        student_name = names[i].strip() if i < len(names) and names[i].strip() else file.filename

        try:
            student_answers = read_answers(file.read(), course["num_questions"], course["num_choices"])
        except ValueError as e:
            flash(f"{student_name}: could not read sheet ({e})")
            continue

        score, total, details = grade(student_answers, answer_key)

        conn.execute(
            """INSERT INTO results (course_id, student_name, set_name, score, total, details_json, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (course_id, student_name, set_name, score, total, json.dumps(details), datetime.now().isoformat())
        )
        saved += 1

    conn.commit()
    conn.close()
    flash(f"Graded {saved} sheet(s).")
    return redirect(url_for("course_detail", course_id=course_id))


@app.route("/course/<int:course_id>/export_csv")
def export_csv(course_id):
    conn = get_db()
    course = conn.execute("SELECT * FROM courses WHERE id=?", (course_id,)).fetchone()
    results = conn.execute(
        "SELECT * FROM results WHERE course_id=? ORDER BY student_name", (course_id,)
    ).fetchall()
    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Student", "Set", "Score", "Total", "Percentage"])
    for r in results:
        pct = round(100 * r["score"] / r["total"], 1) if r["total"] else 0
        writer.writerow([r["student_name"], r["set_name"], r["score"], r["total"], pct])

    filename = f"{course['name']}_{course['section']}_results.csv".replace(" ", "_")
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment;filename={filename}"}
    )


@app.route("/result/<int:result_id>")
def result_detail(result_id):
    conn = get_db()
    result = conn.execute("SELECT * FROM results WHERE id=?", (result_id,)).fetchone()
    course = conn.execute("SELECT * FROM courses WHERE id=?", (result["course_id"],)).fetchone()
    conn.close()
    details = json.loads(result["details_json"])
    return render_template("result.html", result=result, course=course, details=details)


@app.route("/course/<int:course_id>/template")
def download_template(course_id):
    conn = get_db()
    course = conn.execute("SELECT * FROM courses WHERE id=?", (course_id,)).fetchone()
    conn.close()

    png_bytes = generate_template(
        course["num_questions"], course["num_choices"],
        course["name"], course["section"]
    )
    filename = f"{course['name']}_{course['section']}_bubble_sheet.png".replace(" ", "_")
    return Response(
        png_bytes,
        mimetype="image/png",
        headers={"Content-Disposition": f"attachment;filename={filename}"}
    )


@app.route("/course/<int:course_id>/delete", methods=["POST"])
def delete_course(course_id):
    conn = get_db()
    conn.execute("DELETE FROM results WHERE course_id=?", (course_id,))
    conn.execute("DELETE FROM answer_keys WHERE course_id=?", (course_id,))
    conn.execute("DELETE FROM courses WHERE id=?", (course_id,))
    conn.commit()
    conn.close()
    return redirect(url_for("index"))


if __name__ == "__main__":
    init_db()
    app.run(debug=True, host="0.0.0.0", port=5000)
