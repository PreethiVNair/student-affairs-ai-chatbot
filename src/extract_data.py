from pathlib import Path
import json
import pandas as pd
import pymupdf


class PDFExtractor:

    def __init__(self, input_dir, output_dir):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def extract_pdf(self, pdf_path):

        records = []

        with pymupdf.open(pdf_path) as document:

            for page_number, page in enumerate(
                document, start=1
            ):

                text = page.get_text("text")

                links = [
                    link["uri"]
                    for link in page.get_links()
                    if link.get("uri")
                ]

                records.append({
                    "source_file": pdf_path.name,
                    "source_page": page_number,
                    "raw_text": text,
                    "source_links": json.dumps(links)
                })

        return records

    def run(self):

        all_records = []

        pdf_files = sorted(
            self.input_dir.glob("*.pdf")
        )

        if not pdf_files:
            raise FileNotFoundError(
                "No PDF files found in data/raw."
            )

        for pdf_path in pdf_files:

            records = self.extract_pdf(pdf_path)
            all_records.extend(records)

            print(f"Extracted: {pdf_path.name}")

        df = pd.DataFrame(all_records)

        output_path = (
            self.output_dir / "faq_extracted.csv"
        )

        df.to_csv(output_path, index=False)

        print(f"Pages extracted: {len(df)}")
        print(f"Saved to: {output_path}")

        return df


if __name__ == "__main__":

    extractor = PDFExtractor(
        input_dir="data/raw",
        output_dir="data/interim"
    )

    extractor.run()