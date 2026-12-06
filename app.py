#!/usr/bin/env python3
"""
ISOM5160 Homework 3 - Streamlit web-attack detector.

Loads YOUR fine-tuned model from your own Hugging Face Hub repository (not an
unfine-tuned pretrained pipeline) and classifies a request / log-like text as
``benign`` or ``payload`` with a confidence percentage.

Deploy target: Streamlit Community Cloud, Python 3.12, CPU.

Safety: this is a teaching prototype, NOT a production security control.
Human review is required for any real security decision.
"""

import streamlit as st
from transformers import pipeline

# ---------------------------------------------------------------------------
# Configuration - replace the placeholders before deploying
# ---------------------------------------------------------------------------
PATCH_VERSION = "Patch v2"
STUDENT_ID = "21318838"
# Your fine-tuned model on the Hub, in the form username/model-name.
MODEL_REPO = "diorwy/web-attack-detector"

# Cloud configuration required by the brief.
DEVICE = "cpu"
MODEL_KWARGS = {"low_cpu_mem_usage": False}
MAX_INPUT_CHARS = 2000

# Friendly display labels (keys match the model's id2label names).
LABEL_DISPLAY = {
    "benign": "Benign (normal request)",
    "payload": "Payload (possible web attack)",
}
SAFETY_NOTE = (
    "Teaching prototype only - this app is NOT a production security control; "
    "human review is required."
)

EXAMPLE_TEXTS = [
    "(type your own request / log text)",
    # Benign examples (verified correct on the local fine-tuned model).
    "Johnny told this river, \"I'm crossing you in style someday\"",
    "Those wild office parties at The Economist take place in this city",
    # Payload examples: XSS, encoded XSS, SQL injection.
    "sort=<body onload=\"alert('XSS')\"",
    "ID_NOTATION=%22%3E%3Cscript%3Ealert(/xss/)%3C/script%3E",
    "' OR NOT 5533=5869--",
]


@st.cache_resource(show_spinner=False)
def load_classifier():
    """Load the text-classification pipeline from your Hub model (CPU).

    Returns:
        transformers.Pipeline: ready text-classification pipeline.

    Raises:
        OSError: if the model/repo cannot be loaded (handled in the UI).
    """
    return pipeline(
        "text-classification",
        model=MODEL_REPO,
        device=DEVICE,
        model_kwargs=MODEL_KWARGS,
    )


def classify(text, classifier):
    """Classify one text and return a friendly label plus confidence score.

    Args:
        text: cleaned request / log-like string.
        classifier: loaded text-classification pipeline.

    Returns:
        tuple[str, float]: (display label, confidence in [0, 1]).
    """
    result = classifier(text, truncation=True, max_length=512)[0]
    raw_label = result["label"]
    confidence = float(result["score"])
    display = LABEL_DISPLAY.get(raw_label, raw_label)
    return display, confidence


def main():
    """Streamlit entry point: render the page and handle one classification."""
    st.set_page_config(page_title="Web-attack detector (HW3)", layout="centered")
    st.title("Web-Attack Request Detector")
    st.caption(f"Student ID: {STUDENT_ID}  |  {PATCH_VERSION}")
    st.warning(SAFETY_NOTE)

    example = st.selectbox("Example input", EXAMPLE_TEXTS)
    default_text = "" if example.startswith("(type") else example
    text_input = st.text_area("Request or log-like text", value=default_text, height=140)

    if st.button("Analyze", type="primary"):
        cleaned = (text_input or "").strip()

        # Guard: empty input.
        if not cleaned:
            st.warning("Please enter a request or log-like text first.")
            return

        # Guard: over-long input is truncated sensibly, not crashed on.
        truncated = False
        if len(cleaned) > MAX_INPUT_CHARS:
            cleaned = cleaned[:MAX_INPUT_CHARS]
            truncated = True

        try:
            classifier = load_classifier()
            label, confidence = classify(cleaned, classifier)
        except (OSError, RuntimeError, ValueError) as err:
            st.error("The model could not be loaded or scored. Please check the "
                     "Hub repository link and secrets.")
            st.error(f"Details: {err}")
            return

        st.subheader("Result")
        st.write(f"**Prediction:** {label}")
        st.write(f"**Confidence:** {confidence * 100:.1f}%")
        if truncated:
            st.info(f"Input was longer than {MAX_INPUT_CHARS} characters and was truncated.")
        if label.startswith("Payload"):
            st.info("Flagged as a possible attack. Treat as needing manual review.")
        else:
            st.info("No attack signal detected by the model; review is still required.")


if __name__ == "__main__":
    # Print the patch version to the command window when the program runs.
    print(f"Web-attack detector - {PATCH_VERSION}")
    main()
