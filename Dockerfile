FROM zxj-best-checkpoint:20261130-r4
COPY contest_submission.py /app/contest_submission.py
RUN python3 /app/harness.py describe
