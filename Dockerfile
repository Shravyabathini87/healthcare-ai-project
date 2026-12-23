FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt && python training/train.py
EXPOSE 8501
CMD ["streamlit","run","home.py","--server.address=0.0.0.0"]
