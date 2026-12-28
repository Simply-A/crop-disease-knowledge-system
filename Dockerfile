FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DETECTION_DEVICE=cpu DETECTION_WEIGHTS=/weights/best.pt YOLO_CONFIG_DIR=/tmp/Ultralytics YOLO_AUTOINSTALL=false
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && apt-get clean
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0 && pip install --no-cache-dir -r requirements.txt ultralytics==8.4.191
COPY backend/ ./backend/
COPY knowledge/ ./knowledge/
COPY training/models/ ./training/models/
COPY --from=web /web/dist ./frontend/dist/
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
