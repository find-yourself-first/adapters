FROM python:3.12.10-slim
WORKDIR /workspace
RUN pip install --no-cache-dir --timeout 180 setuptools==80.9.0 wheel==0.45.1 && \
    pip install --no-cache-dir --no-build-isolation --timeout 180 jieba==0.42.1 rouge==1.0.1 nltk==3.9.2 numpy==2.3.3 regex==2025.9.18 six==1.17.0 joblib==1.5.2 tqdm==4.67.1 click==8.3.0
