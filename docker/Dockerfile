FROM anima-base:wave10
WORKDIR /app
COPY pyproject.toml .
RUN uv pip install --system -e .
COPY . .
CMD ["python", "-m", "anima_malinois"]
