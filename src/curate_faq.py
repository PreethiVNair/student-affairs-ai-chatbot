from pathlib import Path
import re
import pandas as pd
import pymupdf


class FAQCurator:

    def __init__(self, raw_dir, output_dir):

        self.raw_dir = Path(raw_dir)
        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def extract_lines(self, filename):

        lines = []

        with pymupdf.open(
            self.raw_dir / filename
        ) as document:

            for number, page in enumerate(
                document, start=1
            ):

                # Exclude the sidebar on Registrar page 5
                if filename.startswith("RO_") and number == 5:
                    clip = pymupdf.Rect(
                        0, 0,
                        page.rect.width * 0.69,
                        page.rect.height
                    )
                    text = page.get_text(
                        "text", clip=clip, sort=True
                    )
                else:
                    text = page.get_text(
                        "text", sort=True
                    )

                for line in text.splitlines():

                    line = line.strip()

                    if line:
                        lines.append((number, line))

        return lines

    def is_question(self, line):

        prefixes = (
            "Who ", "Can ", "How ", "When ",
            "Do ", "Will ", "Why ", "After ",
            "I cannot ", "I can’t ", "I can't "
        )

        return (
            line.startswith(prefixes)
            and (
                line.endswith("?")
                or line.lower().startswith(
                    "how to view your timetable"
                )
            )
        )

    def is_noise(self, line):

        prefixes = (
            "Office of the Registrar",
            "Contact Information",
            "Frequently Asked Questions",
            "Updated December",
            "OSAP Queries",
            "Scholarships and Awards",
            "Student Fees –",
            "Client Services –",
            "Student Records –",
            "Continuing Education –",
            "For other OSAP and Awards questions",
            "Winter 2024 Timetables Released"
        )

        return (
            line.startswith(prefixes)
            or line == "Winter 2024"
            or bool(re.fullmatch(
                r"\d{4}-\d{2}-\d{2}.*", line
            ))
        )

    def get_intent(self, index):

        if 1 <= index <= 11:
            return "financial_aid"

        if index in [12, 13]:
            return "account_portal_privacy"

        if index in [
            14, 15, 16, 17, 26, 27, 28, 29
        ]:
            return "fees_payments"

        if index in [18, 24]:
            return "withdrawal_refund"

        return "timetable_courses"

    def parse_document(self, filename, start_id):

        lines = self.extract_lines(filename)

        records = []
        current = None

        for page, line in lines:

            if self.is_noise(line):
                continue

            if line.startswith(
                "Winter 2024 Timetables Released"
            ):
                break

            if self.is_question(line):

                if current:
                    records.append(current)

                current = {
                    "question": line,
                    "answer_lines": [],
                    "pages": {page}
                }

            elif current:

                current["answer_lines"].append(line)
                current["pages"].add(page)

        if current:
            records.append(current)

        result = []

        duplicate_map = {
            20: "F19",
            26: "F15",
            28: "F14",
            29: "F17"
        }

        for index, record in enumerate(
            records, start=start_id
        ):

            faq_id = f"F{index:02d}"
            pages = sorted(record["pages"])

            source_page = (
                str(pages[0])
                if len(pages) == 1
                else f"{pages[0]}-{pages[-1]}"
            )

            result.append({
                "faq_id": faq_id,
                "question": record["question"],
                "answer": " ".join(
                    record["answer_lines"]
                ),
                "intent": self.get_intent(index),
                "source_file": filename,
                "source_page": source_page,
                "source_date": (
                    "December 2023"
                    if filename.startswith("RO_")
                    else "Winter 2024"
                ),
                "source_url": "",
                "verified_date": "",
                "historical": True,
                "conflict_group": (
                    "payment_schedule"
                    if index in [16, 27]
                    else ""
                ),
                "duplicate_of": duplicate_map.get(
                    index, ""
                )
            })

        return result

    def run(self):

        registrar = self.parse_document(
            "RO_FAQ_Winter_2024.pdf", 1
        )

        fees = self.parse_document(
            "Student_Fees_FAQ_Winter_2024.pdf", 26
        )

        if len(registrar) != 25 or len(fees) != 4:

            raise ValueError(
                "Unexpected number of extracted FAQs. "
                f"Registrar: {len(registrar)}, "
                f"Fees: {len(fees)}. "
                "Check question boundaries."
            )

        df = pd.DataFrame(registrar + fees)

        output = (
            self.output_dir / "faq_candidates.csv"
        )

        df.to_csv(output, index=False)

        print(f"Extracted {len(df)} FAQ candidates.")
        print(f"Saved: {output}")

        return df


if __name__ == "__main__":

    curator = FAQCurator(
        raw_dir="data/raw",
        output_dir="data/interim"
    )

    curator.run()