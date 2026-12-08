FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY state.py graph.py github_client.py run.py ./

CMD ["python", "run.py", "--mode", "local"]
