from flask import Flask, request, jsonify 
from flask_cors import CORS
import requests
import os 
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

app = Flask(__name__)
CORS(app)

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

gemini = ChatGoogleGenerativeAI(model="gemini-2.0-flash", api_key=GOOGLE_API_KEY, max_tokens=30000)

@app.route("/")
def hello_world():
    return "<p>Hello, World!</p>"

@app.route("/translate", methods=["GET"])
def respond_translate():
    text = request.args.get('text')
    system_prompt = 'Translate this word into Nahuatl. Return only the translation, nothing else. Word: '
    response = gemini.invoke(system_prompt + text)
    return jsonify({'response': response.content}) 

@app.route("/translate-fact", methods=["GET"])
def respond_translate_fact():
    text = request.args.get('text')

    translation_system_prompt = 'Translate this word into Nahuatl. Return only the translation, nothing else. Word: '
    translation = gemini.invoke(translation_system_prompt + text)

    fact_prompt_prefix = 'In one sentence, briefly describe a cultural fact about Nahuatl related to the word "'
    fact_prompt_suffix = f'" (this means "{text}" in English): '
    fact = gemini.invoke(fact_prompt_prefix + translation.content + fact_prompt_suffix)

    return jsonify({'translation': translation.content, 'fact': fact.content })