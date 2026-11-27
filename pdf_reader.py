
import fitz

# Step 1: Open PDF file
pdf = fitz.open("data/sample.pdf")

# Step 2: Count pages
print("Total pages:", len(pdf))

# Step 3: Extract text from every page
for page_number, page in enumerate(pdf, start=1):

    text = page.get_text("text")

    print("\nPage Number:", page_number)

    print(text)

# Step 4: Close PDF
pdf.close()
