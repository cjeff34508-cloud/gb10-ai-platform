FROM python:3.12-slim

# No build toolchain needed: fastapi, uvicorn, httpx and h11 all ship pure-python or
# aarch64 wheels, which matters on this box.
RUN pip install --no-cache-dir \
      fastapi==0.115.6 \
      "uvicorn[standard]==0.34.0" \
      httpx==0.28.1

WORKDIR /srv
COPY app.py /srv/app.py

EXPOSE 8001
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001", "--log-level", "info"]
