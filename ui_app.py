# ui_app.py
import requests
import streamlit as st

API_URL = "http://localhost:8002/predict"  # FastAPI endpoint

# -----------------------------
# Page config & basic styling
# -----------------------------
st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="📧",
    layout="centered"
)

# Simple CSS tweaks
st.markdown(
    """
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .reportview-container .markdown-text-container {
        font-family: "Segoe UI", sans-serif;
    }
    .small-text {
        font-size: 0.85rem;
        color: #6c757d;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Header / intro
# -----------------------------
st.title("Email Spam Classifier")
st.caption("Fine-tuned DistilBERT model served via FastAPI")

with st.expander("About this demo", expanded=False):
    st.markdown(
        """
        This application demonstrates a **spam detection pipeline** built using:

        - A fine-tuned **DistilBERT** text classification model
        - A **FastAPI** backend for model inference
        - A **Streamlit** frontend for user interaction

        Enter any email or message text below and click **Predict** to see
        whether it is classified as *spam* or *ham*.
        """
    )

# -----------------------------
# Input section
# -----------------------------
st.subheader("Input")

col1, col2 = st.columns([3, 1])

with col1:
    user_text = st.text_area(
        "Email / Message Text",
        height=220,
        placeholder="Paste or type an email here...",
    )

with col2:
    st.markdown("**Example snippets**")
    if st.button("Promo example"):
        user_text = "Congratulations! You have won a free lottery. Click here now."
        st.session_state["user_text"] = user_text
    if st.button("Business example"):
        user_text = "Please find the attached minutes of the meeting scheduled for tomorrow."

# Ensure example buttons update text_area
if "user_text" in st.session_state and not user_text:
    user_text = st.session_state["user_text"]

# -----------------------------
# Prediction section
# -----------------------------
st.subheader("Prediction")

col_left, col_right = st.columns([1, 2])

with col_left:
    predict_clicked = st.button("🔍 Predict")

with col_right:
    st.markdown(
        '<p class="small-text">The model runs on the FastAPI endpoint and returns '
        'the predicted label along with spam/ham probabilities.</p>',
        unsafe_allow_html=True
    )

if predict_clicked:
    if not user_text or not user_text.strip():
        st.warning("Please enter some text before predicting.")
    else:
        with st.spinner("Running model…"):
            try:
                payload = {"text": user_text}
                response = requests.post(API_URL, json=payload, timeout=15)

                if response.status_code == 200:
                    result = response.json()

                    # High-level result card
                    label = result["predicted_label"]
                    spam_prob = result["spam_probability"]
                    ham_prob = result["ham_probability"]

                    if label == "spam":
                        color = "#dc3545"  # red-ish
                    else:
                        color = "#198754"  # green-ish

                    st.markdown(
                        f"""
                        <div style="
                            border-radius: 8px;
                            padding: 16px;
                            background-color: white;
                            border-left: 6px solid {color};
                            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
                        ">
                            <h4 style="margin-bottom: 4px;">Predicted Label: 
                                <span style="color:{color};text-transform:uppercase;">
                                    {label}
                                </span>
                            </h4>
                            <p class="small-text" style="margin-top: 0;">
                                Spam probability and ham probability are shown below.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Probabilities
                    st.write("")
                    st.write("**Spam probability**")
                    st.progress(spam_prob)
                    st.write(f"{spam_prob:.4f}")

                    st.write("")
                    st.write("**Ham probability**")
                    st.progress(ham_prob)
                    st.write(f"{ham_prob:.4f}")

                    # Echo back the text (trimmed) for clarity
                    with st.expander("View input text", expanded=False):
                        st.write(user_text)

                else:
                    st.error(f"API error {response.status_code}: {response.text}")
            except Exception as e:
                st.error(f"Error calling API: {e}")

# -----------------------------
# Footer
# -----------------------------
st.markdown(
    """
    <hr/>
    <p class="small-text">
    MCA Project Demo – Spam Email Classification using DistilBERT, FastAPI, and Streamlit.
    </p>
    """,
    unsafe_allow_html=True
)
