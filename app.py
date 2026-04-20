import streamlit as st
import atexit
from pathlib import Path
from db import Database
from utils.file_utils import save_uploaded_file, is_allowed_file, generate_unique_filename
from utils.logger_setup import get_logger
from inference.segmenter import remove_background


logger = get_logger('app')

if 'db' not in st.session_state:
    logger.info("Initializing database connection")
    db = Database()
    db.init_pool()
    db.init_db()
    st.session_state.db = db
    atexit.register(db.close_pool)

UPLOAD_DIR = Path('uploads')
RESULT_DIR = Path('results')
UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="Background removing", layout="centered")
st.title("Separating the image from the background")

threshold = st.slider(
    "Binarization threshold (0..1)",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.01,
    help="The higher the threshold, the more pixels will be assigned to the background"
)

uploaded_file = st.file_uploader("Send an image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    if not is_allowed_file(uploaded_file.name):
        error_msg = "Unsupported format. Use PNG, JPG, or JPEG."
        st.error(error_msg)
        logger.error(error_msg)
    else:
        orig_path = str(save_uploaded_file(uploaded_file, UPLOAD_DIR))
        st.image(orig_path, caption="Original image", width='stretch')

        if st.button("Remove background"):
            try:
                with st.spinner("Processing..."):
                    result_img = remove_background(orig_path, threshold)

                    result_filename = generate_unique_filename(uploaded_file.name)
                    result_path = str(RESULT_DIR / result_filename)
                    result_img.save(result_path)
                    try:
                        st.session_state.db.save_record(orig_path, result_path, threshold)
                    except Exception as ex:
                        logger.error(f"DB save failed: {ex}")
                        st.warning("Image processed, but not saved to history")

                    st.image(result_path, caption="Without background", width='stretch')
                    st.success(f"Done! Threshold = {threshold}")

            except Exception as ex:
                st.error(f"An error occurred: {ex}")
                logger.exception("Background removal failed")

with st.sidebar:
    st.header("Operation history")
    try:
        history = st.session_state.db.get_recent_records(10)
        if not history:
            st.write("There is nothing yet")
        else:
            for rec in history:
                st.write(f"**{rec['timestamp']}**  \nThreshold: {rec['threshold_used']}  \nFile: {Path(rec['original_image_path']).name}")

    except Exception as ex:
        st.error(f"History error: {ex}")
        logger.exception("Failed to load history")