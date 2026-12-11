import base64
import cv2
from flask import Flask, request, jsonify, render_template
from posture import process

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyse", methods=["POST"])
def analyse_route():
    f = request.files.get("photo")
    view = request.form.get("view", "front")
    if not f:
        return jsonify(error="Photo upload karo."), 400
    out, err = process(f, view)
    if err:
        return jsonify(error=err), 422
    img, result = out
    ok, buf = cv2.imencode(".jpg", img)
    result["image"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)
