import re

def clean_arabic_text(text):

    text = str(text)

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove Arabic diacritics
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)

    # Remove tatweel
    text = text.replace('ـ', '')

    # Keep Arabic letters and spaces
    text = re.sub(r'[^\u0600-\u06FF\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text