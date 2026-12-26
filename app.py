
import pickle
from pathlib import Path

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences



BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "lstm_model (1).h5"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"
MAX_LEN_PATH = BASE_DIR / "max_len.pkl"



@st.cache_resource
def load_resources():

    model = load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    with open(MAX_LEN_PATH, "rb") as f:
        max_len = pickle.load(f)

    return model, tokenizer, max_len


# Load model
try:
    model, tokenizer, max_len = load_resources()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()




def predict_next_word(text):

    sequence = tokenizer.texts_to_sequences([text])[0]

    if not sequence:
        return None

    sequence = pad_sequences(
        [sequence],
        maxlen=max_len - 1,
        padding="pre"
    )

    predictions = model.predict(sequence, verbose=0)

    predicted_index = int(np.argmax(predictions[0]))

    predicted_word = tokenizer.index_word.get(predicted_index)

    return predicted_word




def generate_next_sentence(text, num_words=20):

    generated_words = []

    current_text = text

    for _ in range(num_words):

        next_word = predict_next_word(current_text)

        if next_word is None:
            break

        generated_words.append(next_word)

        current_text += " " + next_word

        # Stop if sentence-ending punctuation is generated
        if next_word.endswith((".", "!", "?")):
            break

    generated_text = text + " " + " ".join(generated_words)

    return generated_text


# --------------------------------
# Streamlit UI
# --------------------------------

st.set_page_config(
    page_title="LSTM Text Prediction",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 LSTM Text Prediction System")

st.write(
    "Predict the next word or generate a sentence "
    "using your trained LSTM model."
)

st.markdown("---")


# --------------------------------
# Select Prediction Mode
# --------------------------------

prediction_mode = st.radio(
    "Choose Prediction Mode:",
    [
        "Next Word Prediction",
        "Next Sentence Generation"
    ],
    horizontal=True
)


# --------------------------------
# User Input
# --------------------------------

user_input = st.text_area(
    "Enter your text:",
    placeholder="Example: I am learning machine learning",
    height=100
)


# --------------------------------
# Next Word Prediction
# --------------------------------

if prediction_mode == "Next Word Prediction":

    if st.button("Predict Next Word", use_container_width=True):

        if not user_input.strip():

            st.warning("Please enter some text.")

        else:

            try:

                next_word = predict_next_word(user_input)

                if next_word:

                    st.success(f"Next Predicted Word: **{next_word}**")

                else:

                    st.warning("Unable to predict. Try different text.")

            except Exception as e:

                st.error(f"Prediction error: {e}")


# --------------------------------
# Next Sentence Generation
# --------------------------------

else:

    num_words = st.slider(
        "Number of words to generate:",
        min_value=5,
        max_value=50,
        value=20
    )

    if st.button("Generate Sentence", use_container_width=True):

        if not user_input.strip():

            st.warning("Please enter some text.")

        else:

            try:

                generated_sentence = generate_next_sentence(
                    user_input,
                    num_words
                )

                st.success("Generated Text:")

                st.write(generated_sentence)

            except Exception as e:

                st.error(f"Generation error: {e}")


# --------------------------------
# Footer
# --------------------------------

st.markdown("---")

st.caption(
    "LSTM-Based Next Word Prediction & "
    "Sentence Generation | TensorFlow + Streamlit"
)
