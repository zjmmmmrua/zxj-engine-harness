FROM zxj-abc-sdk105:fixed
COPY contest_submission.py /app/contest_submission.py
RUN python3 /app/harness.py describe
