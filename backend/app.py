import os
import sys
from pathlib import Path

import cv2
from PIL import Image
from torchvision import transforms

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    send_from_directory,
    send_file,
    abort,
)

from itsdangerous import (
    URLSafeTimedSerializer,
    BadSignature,
    SignatureExpired,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TEMPLATE_DIR = PROJECT_ROOT / "frontend" / "templates"
STATIC_DIR = PROJECT_ROOT / "frontend" / "static"


# ============================================================
# IMPORTS
# ============================================================

from backend.config import (
    MAX_CONTENT_LENGTH,
    ALLOWED_EXTENSIONS,
    UPLOAD_DIR,
)

from backend.api import api
from backend.external_detector import analyze_image_sync
from backend.utils import save_uploaded_file
from backend.model import load_model
from backend.report_generator import generate_report


# ============================================================
# HEATMAP PREPROCESSING
# ============================================================

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# CREATE FLASK APPLICATION
# ============================================================

def create_app():

    app = Flask(
        __name__,
        template_folder=str(TEMPLATE_DIR),
        static_folder=str(STATIC_DIR),
        static_url_path="/static",
    )

    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

    app.secret_key = (
        os.getenv("FLASK_SECRET_KEY")
        or os.urandom(32)
    )

    app.register_blueprint(api)

    # Secure report token generator.
    report_serializer = URLSafeTimedSerializer(
        app.secret_key,
        salt="deepguard-report",
    )

    # Load the local explanation model once.
    heatmap_model = load_model()

    # --------------------------------------------------------
    # HOME
    # --------------------------------------------------------

    @app.route("/")
    def home():

        return render_template("home.html")

    # --------------------------------------------------------
    # UPLOAD PAGE
    # --------------------------------------------------------

    @app.route("/detect")
    def detect_page():

        return render_template("detect.html")

    # --------------------------------------------------------
    # PREDICT + GENERATE HEATMAP
    # --------------------------------------------------------

    @app.route("/web-predict", methods=["POST"])
    def web_predict():

        image_path = None

        try:

            if "file" not in request.files:

                flash("Please select an image to analyze.")

                return redirect(url_for("detect_page"))

            uploaded_file = request.files["file"]

            if not uploaded_file.filename:

                flash("Please select an image to analyze.")

                return redirect(url_for("detect_page"))

            extension = uploaded_file.filename.rsplit(".", 1)

            if (
                len(extension) != 2
                or extension[1].lower() not in ALLOWED_EXTENSIONS
            ):

                flash(
                    "Please upload a JPG, JPEG, PNG, or WEBP image."
                )

                return redirect(url_for("detect_page"))

            # ------------------------------------------------
            # SAVE UPLOADED IMAGE
            # ------------------------------------------------

            image_path = Path(
                save_uploaded_file(uploaded_file)
            )

            # Validate uploaded image.

            image = cv2.imread(str(image_path))

            if image is None:

                image_path.unlink(missing_ok=True)

                flash(
                    "The uploaded file is not a valid readable image."
                )

                return redirect(url_for("detect_page"))

            # ------------------------------------------------
            # IMAGE CLASSIFICATION
            # ------------------------------------------------

            external_result = analyze_image_sync(
                str(image_path)
            )

            status = external_result.get("status")

            if not status:

                raise RuntimeError(
                    "Reality Defender did not return a detection status."
                )

            # ------------------------------------------------
            # LOCAL MODEL EXPLANATION
            # ------------------------------------------------

            with Image.open(image_path) as source:

                image_rgb = source.convert("RGB")

                image_tensor = IMAGE_TRANSFORM(image_rgb)

            local_prediction = heatmap_model.predict(
                image_tensor
            )

            heatmap_path = (
                Path(UPLOAD_DIR)
                / f"{image_path.stem}_heatmap.jpg"
            )

            heatmap_model.generate_heatmap(
                image_tensor=image_tensor,
                original_image_path=image_path,
                output_path=heatmap_path,
                target_class=local_prediction,
            )

            # ------------------------------------------------
            # CREATE SECURE REPORT TOKEN
            # ------------------------------------------------

            report_token = report_serializer.dumps({

                "prediction": str(status),

                "image_filename": image_path.name,

                "heatmap_filename": heatmap_path.name,

            })

            # ------------------------------------------------
            # DISPLAY RESULT PAGE
            # ------------------------------------------------

            return render_template(

                "result.html",

                prediction=status,

                image_filename=image_path.name,

                heatmap_filename=heatmap_path.name,

                result_provider="Reality Defender",

                local_explanation_label=(
                    "REAL" if local_prediction == 0 else "FAKE"
                ),

                report_token=report_token,

            )

        except ValueError as error:

            app.logger.warning(
                "Image analysis input error: %s",
                error
            )

            flash(str(error))

            return redirect(url_for("detect_page"))

        except Exception:

            app.logger.exception(
                "DeepGuard image analysis failed"
            )

            flash(
                "Image analysis or heatmap generation failed. "
                "Please try again."
            )

            return redirect(url_for("detect_page"))

    # --------------------------------------------------------
    # DOWNLOAD PDF REPORT
    # --------------------------------------------------------

    @app.route("/download-report/<token>", methods=["GET"])
    def download_report(token):

        try:

            # Validate report token.
            # Download link is valid for 24 hours.

            report_data = report_serializer.loads(
                token,
                max_age=86400,
            )

        except SignatureExpired:

            abort(
                410,
                description=(
                    "Report link has expired. "
                    "Please analyze the image again."
                ),
            )

        except BadSignature:

            abort(
                400,
                description="Invalid report download link.",
            )

        try:

            prediction = report_data["prediction"]

            image_filename = report_data["image_filename"]

            heatmap_filename = report_data["heatmap_filename"]

            # ------------------------------------------------
            # LOCATE ORIGINAL IMAGE AND HEATMAP
            # ------------------------------------------------

            upload_root = Path(UPLOAD_DIR).resolve()

            image_path = (
                upload_root / image_filename
            ).resolve()

            heatmap_path = (
                upload_root / heatmap_filename
            ).resolve()

            # Prevent access outside the upload directory.

            if (
                image_path.parent != upload_root
                or heatmap_path.parent != upload_root
            ):

                abort(400)

            if not image_path.is_file():

                abort(
                    404,
                    description="Original image is no longer available.",
                )

            # Heatmap is optional in the report.

            if not heatmap_path.is_file():

                heatmap_path = None

            # ------------------------------------------------
            # GENERATE PDF REPORT
            # ------------------------------------------------

            pdf_buffer = generate_report(

                image_path=image_path,

                prediction=prediction,

                heatmap_path=heatmap_path,

            )

        except (KeyError, TypeError):

            abort(
                400,
                description="Invalid report data.",
            )

        # ----------------------------------------------------
        # AUTOMATIC PDF DOWNLOAD
        # ----------------------------------------------------

        response = send_file(

            pdf_buffer,

            mimetype="application/pdf",

            as_attachment=True,

            download_name="DeepGuard_Analysis_Report.pdf",

            max_age=0,

        )

        response.headers["Cache-Control"] = "no-store"

        return response

    # --------------------------------------------------------
    # SERVE UPLOADED IMAGES AND HEATMAPS
    # --------------------------------------------------------

    @app.route("/uploads/<path:filename>")
    def uploaded_image(filename):

        return send_from_directory(

            str(UPLOAD_DIR),

            filename,

            as_attachment=False,

        )

    # --------------------------------------------------------
    # NOT FOUND
    # --------------------------------------------------------

    @app.errorhandler(404)
    def page_not_found(error):

        return render_template("home.html"), 404

    return app


# ============================================================
# APPLICATION INSTANCE
# ============================================================

app = create_app()


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("DeepGuard Backend")
    print("=" * 60)
    print("Home:       http://127.0.0.1:5000/")
    print("Upload:     http://127.0.0.1:5000/detect")
    print("API health: http://127.0.0.1:5000/api/health")
    print("PDF Report: Enabled")
    print("=" * 60)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
    )