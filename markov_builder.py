from pypdf import PdfReader
import os
import re
import glob
import markovify
from dotenv import load_dotenv
from wordfreq import zipf_frequency

load_dotenv()
pdf_path = os.getenv('PDF_PATH')
models_path = os.getenv('MODELS_PATH')


def _is_likely_split_word(left, right):
    combined_frequency = zipf_frequency(left + right, "en")
    fragment_frequency = max(
        zipf_frequency(left.lower(), "en"),
        zipf_frequency(right.lower(), "en"),
    )
    return combined_frequency >= 3.0 and combined_frequency >= fragment_frequency + 1.0


def _join_likely_split_words(text):
    parts = re.findall(r"[A-Za-z]+|[^A-Za-z]+", text)
    result = []
    index = 0

    while index < len(parts):
        if not re.fullmatch(r"[A-Za-z]+", parts[index]):
            result.append(parts[index])
            index += 1
            continue

        fragments = [parts[index]]
        cursor = index
        while (
            len(fragments) < 3
            and cursor + 2 < len(parts)
            and parts[cursor + 1].isspace()
            and re.fullmatch(r"[A-Za-z]+", parts[cursor + 2])
        ):
            fragments.append(parts[cursor + 2])
            cursor += 2

        best_count = 1
        for count in range(2, len(fragments) + 1):
            combined = "".join(fragments[:count])
            combined_frequency = zipf_frequency(combined.lower(), "en")
            fragment_frequency = max(
                zipf_frequency(fragment.lower(), "en")
                for fragment in fragments[:count]
            )
            if combined_frequency >= 3.0 and combined_frequency >= fragment_frequency + 0.5:
                best_count = count

        if best_count > 1:
            result.append("".join(fragments[:best_count]))
            index += best_count * 2 - 1
        else:
            result.append(parts[index])
            index += 1

    return "".join(result)


def _clean_page_text(text):
    # Soft hyphens are discretionary and can split words across extracted lines.
    text = text.replace("\u00ad", "")

    # Preserve the existing handling for words hyphenated at a line break.
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

    paragraphs = []
    current = ""

    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            if current:
                paragraphs.append(current)
                current = ""
            continue

        if not current:
            current = line
            continue

        end = re.search(r"([A-Za-z]+)$", current)
        start = re.match(r"^([A-Za-z]+)", line)
        if end and start and _is_likely_split_word(end.group(1), start.group(1)):
            current = (
                current[:end.start(1)]
                + end.group(1)
                + start.group(1)
                + line[start.end(1):]
            )
        else:
            current += " " + line

    if current:
        paragraphs.append(current)

    return "\n\n".join(_join_likely_split_words(paragraph) for paragraph in paragraphs)


def extract_and_clean_pdf(path):
    reader = PdfReader(path)
    pages = []

    for page in reader.pages:
        text = page.extract_text()
        if text and text.strip():
            cleaned_page = _clean_page_text(text)
            if cleaned_page:
                pages.append(cleaned_page)

    return "\n\n".join(pages)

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

#build_all_models()