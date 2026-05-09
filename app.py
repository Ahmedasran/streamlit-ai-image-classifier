import streamlit as st
from transformers import pipeline
from PIL import Image

# تحميل المودل
classifier = pipeline(
    "image-classification",
    model="microsoft/resnet-50"
)

# عنوان التطبيق
st.title("🖼️ Image Classification App")

st.write("ارفع صورة وسيتم تحليلها بالذكاء الاصطناعي")

# رفع الصورة
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # فتح الصورة
    image = Image.open(uploaded_file)

    # عرض الصورة
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # تحليل الصورة
    with st.spinner("Analyzing Image..."):
        results = classifier(image)

    # عرض النتائج
    st.subheader("Prediction Results")

    for result in results[:5]:
        label = result["label"]
        score = result["score"]

        st.write(f"### {label}")
        st.progress(float(score))
        st.write(f"Confidence: {score:.2%}")