from pypdf import PdfReader
import os
import re
import glob
import markovify
from dotenv import load_dotenv

load_dotenv()
pdf_path = os.getenv('PDF_PATH')
models_path = os.getenv('MODELS_PATH')


def extract_and_clean_pdf(path):
    reader = PdfReader(path)
    raw_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            raw_text.append(text)

    full_text = "\n".join(raw_text)

    full_text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', full_text)
    full_text = re.sub(r'(?<!\n)\n(?!\n)', ' ', full_text)
    full_text = re.sub(r'\s+', ' ', full_text)

    return full_text

def build_all_models(state_size=2, overwrite=False):
    pdf_files = glob.glob(f"{pdf_path}/*.pdf")
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_path}")

    for file_path in pdf_files:
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        json_path = os.path.join(models_path, f"{base_name}.json")

        # Skip if already processed (unless overwrite=True)
        if os.path.exists(json_path) and not overwrite:
            print(f"Skipping (already exists): {base_name}.json")
            continue

        print(f"Processing: {file_path}")
        clean_text = extract_and_clean_pdf(file_path)

        if len(clean_text.strip()) > 0:
            # Build and immediately save the individual model
            model = markovify.Text(clean_text, state_size=state_size, retain_original=False)
            with open(json_path, "w", encoding="utf-8") as f:
                f.write(model.to_json())
            print(f"Saved: {json_path}")

def load_and_combine_models(specific_files=None, weights=None):
    """Loads saved JSON models and merges them on the fly."""
    if specific_files:
        json_files = [os.path.join(models_path, f) for f in specific_files]
    else:
        json_files = glob.glob(os.path.join(models_path, "*.json"))

    if not json_files:
        raise FileNotFoundError("No JSON models found to combine.")

    loaded_models = []
    for json_path in json_files:
        with open(json_path, "r", encoding="utf-8") as f:
            loaded_models.append(markovify.Text.from_json(f.read()))

    # Combine the loaded models (optional weights can bias specific documents)
    return markovify.combine(loaded_models, weights=weights)

#build_all_models(state_size=2, overwrite=False)