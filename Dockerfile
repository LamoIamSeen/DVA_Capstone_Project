# DVA web app container
#   docker build -t dva .
#   docker run -p 8000:8000 -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" dva
FROM python:3.13-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

EXPOSE 8000
# One worker process: jobs and the job queue live in memory, so keep -w 1.
CMD ["gunicorn", "-w", "1", "--threads", "8", "--timeout", "600", "-b", "0.0.0.0:8000", "app:app"]
