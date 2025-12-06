import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

st.set_page_config(page_title="Mask Detection App", layout="centered")

# ======================
# Load YOLO model
# ======================
@st.cache_resource
def load_model():
    model = YOLO("best.pt")   # thay bằng đường dẫn mô hình của bạn
    return model

model = load_model()

st.title("😷 Mask Detection Prototype")
st.write("Upload một ảnh và hệ thống sẽ dự đoán người đeo / không đeo khẩu trang.")

uploaded_file = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Đọc ảnh
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Ảnh gốc", use_column_width=True)

    # Convert sang numpy để YOLO xử lý
    img_np = np.array(image)

    # ======================
    # Run YOLO inference
    # ======================
    with st.spinner("Đang phát hiện..."):
        results = model(img_np)[0]   # chỉ lấy kết quả đầu tiên

    # ======================
    # Vẽ bounding boxes
    # ======================
    annotated = results.plot()  # YOLO tự vẽ box, label, confidence

    st.image(annotated, caption="Kết quả phát hiện", use_column_width=True)

    # ======================
    # Thống kê kết quả
    # ======================
    st.subheader("📊 Thông tin dự đoán:")

    class_counts = {}
    for box in results.boxes:
        cls = int(box.cls[0])
        class_counts[model.names[cls]] = class_counts.get(model.names[cls], 0) + 1

    for cls, count in class_counts.items():
        st.write(f"**{cls}**: {count}")

    if "without_mask" in class_counts:
        st.error("⚠ Phát hiện người **KHÔNG đeo khẩu trang**!")
    else:
        st.success("✔ Tất cả người đều đeo khẩu trang.")

