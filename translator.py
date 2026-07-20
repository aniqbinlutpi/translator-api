import os
from huggingface_hub import InferenceClient

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

def dummy_translate(source, target, text):
    if source.lower() == "bm" and target.lower() == "kelantan":
        return "Demo nok gi mano?"
    if source.lower() == "kelantan" and target.lower() == "bm":
        return "Awak hendak pergi ke mana?"
    return f"[Dummy Translation] {text}"

def translate(source, target, text):
    hf_token = os.getenv("HF_TOKEN")
    
    # Check if HF_TOKEN is configured
    if not hf_token or not hf_token.strip():
        print("Warning: HF_TOKEN is not configured. Falling back to dummy translation.")
        return dummy_translate(source, target, text)
        
    client = InferenceClient(api_key=hf_token)
    
    system_prompt = (
        "Anda adalah seorang penterjemah mahir antara Bahasa Melayu Standard (BM) dan Dialek Kelantan (Bahaso Kelate).\n"
        "Tugas anda adalah menterjemah teks input dengan tepat mengikut dialek sasaran yang asli.\n"
        "PANDUAN:\n"
        "- Tukar kata ganti nama (saya -> ambo/kito, awak -> demo).\n"
        "- Gunakan loghat Kelantan (makan -> make, dengan -> dege, kawan -> sae, pergi -> gi, kapal terbang -> kapal tere/belon).\n"
        "- Kembalikan HASIL TERJEMAHAN SAHAJA tanpa sebarang penjelasan, nota kaki, ulasan, atau tanda petikan."
    )
    
    if source.lower() == "bm" and target.lower() == "kelantan":
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Terjemah dari BM ke Kelantan: 'Saya hendak pergi ke kedai esok pagi.'"},
            {"role": "assistant", "content": "Ambo nok gi kedai esok pagi."},
            {"role": "user", "content": f"Terjemah dari BM ke Kelantan: '{text}'"}
        ]
    elif source.lower() == "kelantan" and target.lower() == "bm":
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Terjemah dari Kelantan ke BM: 'Ambo nok gi kedai esok pagi.'"},
            {"role": "assistant", "content": "Saya hendak pergi ke kedai esok pagi."},
            {"role": "user", "content": "Terjemah dari Kelantan ke BM: 'Demo nok gi mano?'"},
            {"role": "assistant", "content": "Awak hendak pergi ke mana?"},
            {"role": "user", "content": f"Terjemah dari Kelantan ke BM: '{text}'"}
        ]
    else:
        # Generic fallback prompt
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Terjemah dari '{source}' ke '{target}': '{text}'"}
        ]
        
    try:
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            max_tokens=512,
            temperature=0.3
        )
        translated_text = response.choices[0].message.content.strip()
        
        # Clean up optional wrapper quotes
        if (translated_text.startswith('"') and translated_text.endswith('"')) or \
           (translated_text.startswith("'") and translated_text.endswith("'")):
            translated_text = translated_text[1:-1].strip()
            
        return translated_text
        
    except Exception as e:
        print(f"Error calling Hugging Face API via SDK: {e}. Falling back to dummy translation.")
        return dummy_translate(source, target, text)