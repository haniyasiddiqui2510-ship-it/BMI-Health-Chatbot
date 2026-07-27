import streamlit as st
import json
import random
import pickle
import numpy as np
import nltk

from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model

# Download tokenizer (first run only)
nltk.download("punkt")
nltk.download("wordnet")

lemmatizer = WordNetLemmatizer()

# Load chatbot files
model = load_model("chatbot_model.keras")
intents = json.loads(open("bmi_chatbot_intents.json").read())

words = pickle.load(open("words.pkl", "rb"))
classes = pickle.load(open("classes.pkl", "rb"))


def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [
        lemmatizer.lemmatize(word.lower())
        for word in sentence_words
    ]
    return sentence_words


def bag_of_words(sentence):

    sentence_words = clean_up_sentence(sentence)

    bag = [0] * len(words)

    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1

    return np.array(bag)


def predict_class(sentence):

    bow = bag_of_words(sentence)

    res = model.predict(np.array([bow]), verbose=0)[0]

    ERROR_THRESHOLD = 0.25

    results = [
        [i, r]
        for i, r in enumerate(res)
        if r > ERROR_THRESHOLD
    ]

    results.sort(key=lambda x: x[1], reverse=True)

    return_list = []

    for r in results:

        return_list.append(
            {
                "intent": classes[r[0]],
                "probability": str(r[1])
            }
        )

    return return_list


def get_response(intents_list, intents_json):

    if len(intents_list) == 0:
        return "Sorry, I didn't understand. Please ask another BMI-related question."

    tag = intents_list[0]["intent"]

    list_of_intents = intents_json["intents"]

    for i in list_of_intents:

        if i["tag"] == tag:

            return random.choice(i["responses"])


st.set_page_config(
    page_title="BMI Chatbot",
    page_icon="💪"
)

st.title("💪 BMI Calculator Chatbot")

st.write("Ask me anything about BMI!")

message = st.text_input("You")

if st.button("Send"):

    ints = predict_class(message)

    res = get_response(ints, intents)

    st.success(res)