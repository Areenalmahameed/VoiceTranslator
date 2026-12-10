import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

import warnings
warnings.filterwarnings("ignore")

from transformers.utils import logging
logging.set_verbosity_error()

import librosa
import sounddevice as sd
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

print("جاري تجهيز نماذج الصوت والترجمة...")


speech_to_text = pipeline("automatic-speech-recognition", model="openai/whisper-tiny")


en_ar_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ar")
en_ar_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-ar")

ar_en_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-ar-en")
ar_en_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-ar-en")

def smart_translate(text):

    sentences = [s.strip() for s in text.split(".") if s.strip()]
    if not sentences:
        sentences = [text]

    translated_parts = []
    is_arabic = any("\u0600" <= char <= "\u06FF" for char in text)

    for sentence in sentences:
        if is_arabic:
            inputs = ar_en_tokenizer(sentence, return_tensors="pt", padding=True, truncation=True, max_length=512)
            outputs = ar_en_model.generate(**inputs, max_new_tokens=512)
            translated_parts.append(ar_en_tokenizer.decode(outputs[0], skip_special_tokens=True))
        else:
            inputs = en_ar_tokenizer(sentence, return_tensors="pt", padding=True, truncation=True, max_length=512)
            outputs = en_ar_model.generate(**inputs, max_new_tokens=512)
            translated_parts.append(en_ar_tokenizer.decode(outputs[0], skip_special_tokens=True))

    prefix = "🇬🇧 الإنجليزية: " if is_arabic else "🇯🇴 العربية: "
    return prefix + " ".join(translated_parts)

print("\n النظام المتكامل جاهز!")

while True:
    print("\n--- اختر العملية المطلوبة ---")
    print("1 - إدخال نص أو فقرة طويلة وترجمتها")
    print("2 - تحويل ملف صوتي (.wav) إلى نص وترجمته")
    print("3 - التحدث مباشرة في مايكروفون اللابتوب (5 ثوانٍ)")
    print("4 - خروج")

    choice = input("اختيارك (1 / 2 / 3 / 4): ").strip()

    if choice == "1":
        print("اكتب أو الصق النص ثم اضغط Enter (ولإنهاء الإدخال اكتب كلمة 'تم' في سطر جديد):")
        lines = []
        while True:
            line = input()
            if line.strip() == "تم":
                break
            lines.append(line)
        full_text = " ".join(lines).strip()
        if full_text:
            print(smart_translate(full_text))

    elif choice == "2":
        audio_path = input("اكتب اسم الملف الصوتي (مثلاً Recording.wav): ").strip()
        if os.path.exists(audio_path):
            print("🎙️ جاري تحليل الملف الصوتي...")
            audio_data, _ = librosa.load(audio_path, sr=16000)
            extracted_text = speech_to_text(audio_data)["text"].strip()
            print(f"📝 النص المستخرج: {extracted_text}")
            print(smart_translate(extracted_text))
        else:
            print(" الملف غير موجود! تأكد من وضعه داخل مجلد المشروع.")

    elif choice == "3":
        sample_rate = 16000
        duration = 5  # مدة التسجيل بالثواني
        print(f"🔴 ابدأ التحدث الآن في المايكروفون لمدة {duration} ثوانٍ...")

        recording = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
        print("⏹انتهى التسجيل! جاري التحويل والترجمة...")

        audio_data = recording.flatten()
        extracted_text = speech_to_text(audio_data)["text"].strip()
        print(f" النص المستخرج: {extracted_text}")
        print(smart_translate(extracted_text))

    elif choice == "4":
        print("بالتوفيق في التاسك!")
        break
    else:
        print("خيار غير صحيح، اختر رقماً من 1 إلى 4.")