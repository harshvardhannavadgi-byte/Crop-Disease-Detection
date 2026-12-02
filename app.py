import os
import sqlite3
from datetime import datetime

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Crop Pest & Disease Detection",
    page_icon="🌱",
    layout="wide"
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "results/best_finetuned_model.pth"
DATABASE_PATH = "predictions.db"

CLASS_NAMES = [
    "Chilli_Healthy",
    "Chilli_White_Spot",
    "Cotton_Bacterial_Blight",
    "Cotton_Curl_Virus",
    "Cotton_Healthy",
    "Groundnut_Healthy",
    "Groundnut_Late_Leaf_Spot",
    "Rice_Brown_Spot",
    "Rice_Healthy",
    "Rice_Leaf_Blast",
    "Tomato_Healthy",
    "Tomato_Leaf_Blight",
    "Tomato_Septoria_Leaf_Spot",
    "Wheat_Brown_Rust",
    "Wheat_Healthy",
    "Wheat_Yellow_Rust"
]

NUM_CLASSES = len(CLASS_NAMES)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():

    model = models.resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    # Support the checkpoint format used during training
    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model = model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# DATABASE
# ============================================================

def create_database():

    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()

    # Create table if it does not exist
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            crop TEXT,
            condition TEXT,
            confidence REAL,
            status TEXT,
            image_name TEXT,
            prediction_date TEXT,
            prediction_time TEXT,
            location TEXT,
            latitude REAL,
            longitude REAL
        )
    """)

    # Check existing columns
    cursor.execute("PRAGMA table_info(predictions)")

    columns = [
        row[1]
        for row in cursor.fetchall()
    ]

    # --------------------------------------------------------
    # Migrate old column names
    # --------------------------------------------------------

    if "image" in columns and "image_name" not in columns:
        cursor.execute("""
            ALTER TABLE predictions
            RENAME COLUMN image TO image_name
        """)

    if "date" in columns and "prediction_date" not in columns:
        cursor.execute("""
            ALTER TABLE predictions
            RENAME COLUMN date TO prediction_date
        """)

    if "time" in columns and "prediction_time" not in columns:
        cursor.execute("""
            ALTER TABLE predictions
            RENAME COLUMN time TO prediction_time
        """)

    # --------------------------------------------------------
    # Add GIS columns if missing
    # --------------------------------------------------------

    cursor.execute("PRAGMA table_info(predictions)")

    columns = [
        row[1]
        for row in cursor.fetchall()
    ]

    if "location" not in columns:
        cursor.execute("""
            ALTER TABLE predictions
            ADD COLUMN location TEXT
        """)

    if "latitude" not in columns:
        cursor.execute("""
            ALTER TABLE predictions
            ADD COLUMN latitude REAL
        """)

    if "longitude" not in columns:
        cursor.execute("""
            ALTER TABLE predictions
            ADD COLUMN longitude REAL
        """)

    conn.commit()
    conn.close()

def save_prediction(
    crop,
    condition,
    confidence,
    status,
    image_name,
    prediction_date,
    prediction_time,
    location,
    latitude,
    longitude
):

    conn = sqlite3.connect(DATABASE_PATH)

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions (
            crop,
            condition,
            confidence,
            status,
            image_name,
            prediction_date,
            prediction_time,
            location,
            latitude,
            longitude
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        crop,
        condition,
        confidence,
        status,
        image_name,
        prediction_date,
        prediction_time,
        location,
        latitude,
        longitude
    ))

    conn.commit()
    conn.close()


def get_predictions():
    conn = sqlite3.connect(DATABASE_PATH)

    df = pd.read_sql_query(
        """
        SELECT
            id AS ID,
            crop AS Crop,
            condition AS Condition,
            confidence AS Confidence,
            status AS Status,
            image_name AS Image,
            prediction_date AS Date,
            prediction_time AS Time,
            location AS Location,
            latitude AS Latitude,
            longitude AS Longitude
        FROM predictions
        ORDER BY id DESC
        """,
        conn
    )

    conn.close()

    return df


# Create database
create_database()


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_image(image):

    model = load_model()

    image = image.convert("RGB")

    tensor = transform(image)

    tensor = tensor.unsqueeze(0)

    tensor = tensor.to(DEVICE)

    with torch.no_grad():

        output = model(tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = predicted_class.item()

    confidence = confidence.item() * 100

    class_name = CLASS_NAMES[predicted_class]

    # --------------------------------------------------------
    # Convert class name into crop + condition
    # --------------------------------------------------------

    parts = class_name.split("_")

    crop = parts[0]

    condition = " ".join(parts[1:])

    condition = condition.replace(
        "Leaf ",
        "Leaf "
    )

    condition = condition.title()

    # --------------------------------------------------------
    # Healthy / Disease status
    # --------------------------------------------------------

    if "Healthy" in class_name:

        status = "Healthy"
        status_message = "No disease detected"

    else:

        status = "Disease Detected"
        status_message = "Crop disease detected"

    return (
        crop,
        condition,
        confidence,
        status,
        status_message,
        class_name
    )


# ============================================================
# HEADER
# ============================================================

st.title(
    "🌱 Crop Pest & Disease Detection"
)

st.write(
    "Upload a crop or leaf image and the AI model "
    "will predict the crop condition."
)

st.divider()


# ============================================================
# IMAGE UPLOAD
# ============================================================

st.subheader("📷 Upload a Crop Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


# ============================================================
# LOCATION INPUT
# ============================================================

location = ""
latitude = 0.0
longitude = 0.0

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        width=500
    )

    st.divider()

    # --------------------------------------------------------
    # LOCATION
    # --------------------------------------------------------

    st.subheader("📍 Crop Location")

    location = st.text_input(
        "Location",
        placeholder="Example: Bengaluru, Karnataka"
    )

    col1, col2 = st.columns(2)

    with col1:

        latitude = st.number_input(
            "Latitude",
            value=0.0,
            format="%.6f"
        )

    with col2:

        longitude = st.number_input(
            "Longitude",
            value=0.0,
            format="%.6f"
        )

    st.write("")


    # ========================================================
    # ANALYZE BUTTON
    # ========================================================

    analyze_button = st.button(
        "🔍 Analyze Image",
        type="primary"
    )


    if analyze_button:

        with st.spinner(
            "AI model is analyzing the image..."
        ):

            (
                crop,
                condition,
                confidence,
                status,
                status_message,
                class_name
            ) = predict_image(image)


        st.success("Analysis Complete!")


        # ====================================================
        # PREDICTION RESULT
        # ====================================================

        st.header("🌱 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.caption("🌾 Crop")

            st.subheader(crop)

        with col2:

            st.caption("🎯 Confidence")

            st.subheader(
                f"{confidence:.2f}%"
            )


        st.caption("🔬 Condition")

        st.subheader(condition)


        # ====================================================
        # STATUS
        # ====================================================

        st.subheader("📋 Status")

        if status == "Healthy":

            st.success(
                f"✅ {status_message}"
            )

        else:

            st.warning(
                f"⚠️ {status_message}"
            )


        # ====================================================
        # SAVE TO DATABASE
        # ====================================================

        now = datetime.now()

        current_date = now.strftime(
            "%Y-%m-%d"
        )

        current_time = now.strftime(
            "%H:%M:%S"
        )

        save_prediction(
        crop=crop,
        condition=condition,
        confidence=confidence,
        status=status,
        image_name=uploaded_file.name,
        prediction_date=current_date,
        prediction_time=current_time,
        location=location,
        latitude=latitude,
        longitude=longitude
    )

        st.success(
            "✅ Prediction saved to database!"
        )


        st.info(
            "This prediction is generated using "
            "the fine-tuned ResNet-50 deep learning model."
        )


# ============================================================
# LOAD DATABASE DATA
# ============================================================

df = get_predictions()


# ============================================================
# PREDICTION HISTORY
# ============================================================

# ============================================================
# PREDICTION HISTORY
# ============================================================

st.write("## 📊 Prediction History")

if not df.empty:

    st.write(f"**Total Predictions: {len(df)}**")

    history_df = df[
        [
            "ID",
            "Crop",
            "Condition",
            "Confidence",
            "Status",
            "Image",
            "Date",
            "Time"
        ]
    ].copy()

    history_df["Confidence"] = history_df["Confidence"].apply(
        lambda x: f"{x:.2f}%"
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info("No predictions have been recorded yet.")


# ============================================================
# DATA ANALYTICS
# ============================================================

st.divider()

st.header("📊 Data Analytics")

if not df.empty:

    # --------------------------------------------------------
    # SUMMARY METRICS
    # --------------------------------------------------------

    total_predictions = len(df)

    disease_count = len(
        df[df["Status"] == "Disease Detected"]
    )

    healthy_count = len(
        df[df["Status"] == "Healthy"]
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Total Predictions",
            total_predictions
        )

    with col2:

        st.metric(
            "Diseases Detected",
            disease_count
        )

    with col3:

        st.metric(
            "Healthy",
            healthy_count
        )


    # --------------------------------------------------------
    # CROP DISTRIBUTION
    # --------------------------------------------------------

    st.subheader("🌾 Crop Distribution")

    crop_counts = (
        df["Crop"]
        .value_counts()
        .rename("Predictions")
    )

    st.bar_chart(
        crop_counts
    )


    # --------------------------------------------------------
    # CONDITION DISTRIBUTION
    # --------------------------------------------------------

    st.subheader("🔬 Condition Distribution")

    condition_counts = (
        df["Condition"]
        .value_counts()
        .rename("Predictions")
    )

    st.bar_chart(
        condition_counts
    )


    # --------------------------------------------------------
    # CONFIDENCE ANALYSIS
    # --------------------------------------------------------

    st.subheader("🎯 Prediction Confidence")

    average_confidence = (
        df["Confidence"].mean()
    )

    st.metric(
        "Average Confidence",
        f"{average_confidence:.2f}%"
    )


    confidence_data = (
        df[["Condition", "Confidence"]]
        .copy()
    )

    confidence_data = (
        confidence_data
        .reset_index(drop=True)
    )

    st.bar_chart(
        confidence_data.set_index(
            "Condition"
        )
    )


else:

    st.info(
        "Analytics will appear after predictions "
        "are recorded."
    )


# ============================================================
# GEOGRAPHIC DISTRIBUTION
# ============================================================

st.divider()

st.header("🗺️ Geographic Distribution")

if not df.empty:

    map_df = df[
        [
            "Latitude",
            "Longitude"
        ]
    ].copy()

    map_df = map_df.dropna()

    map_df = map_df[
        (map_df["Latitude"] != 0) |
        (map_df["Longitude"] != 0)
    ]

    if not map_df.empty:

        st.map(
            map_df,
            latitude="Latitude",
            longitude="Longitude",
            zoom=5
        )

        st.caption(
            "Map shows the geographic locations "
            "associated with recorded crop predictions."
        )

    else:

        st.info(
            "No valid geographic coordinates "
            "have been recorded yet."
        )

else:

    st.info(
        "Geographic distribution will appear "
        "after predictions with location data "
        "are recorded."
    )


# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()

st.header("🤖 Model Information")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Model",
        "ResNet-50"
    )

with col2:

    st.metric(
        "Classes",
        NUM_CLASSES
    )

with col3:

    st.metric(
        "Device",
        "GPU (CUDA)" if DEVICE.type == "cuda"
        else "CPU"
    )


st.info(
    "The system uses a fine-tuned ResNet-50 "
    "deep learning model trained for classification "
    "of selected crop health and disease conditions."
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Computer Vision Based Pest and Disease Detection "
    "System for Agricultural Crops"
)

st.caption(
    "Academic Project • PRJ_676"
)