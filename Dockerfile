# Use official Python 3.10 slim image for a lightweight CPU environment
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files into the container
COPY . .

# Inform users how to run the pipeline
# The exact sandbox test command expected by the judges
ENTRYPOINT ["python", "rank.py"]
CMD ["--candidates", "sample_candidates.json", "--out", "submission.csv"]
