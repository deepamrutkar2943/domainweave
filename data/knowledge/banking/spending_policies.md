# Banking Transaction Monitoring Policies

## 1. Unusual Spending Thresholds
A transaction is classified as unusual if any of the following apply:
- Single transaction amount exceeds $1,000 USD.
- Cross-border merchant location differs from the customer's home city (`Seattle, US`) without prior travel notice.
- High-value electronics purchases occurring between 00:00 and 05:00 UTC.

## 2. Fraud Flagging & Card Controls
Placing a fraud review flag or temporary freeze on a transaction (`flag_suspicious_transaction`) is a state-changing write operation and requires explicit customer or analyst approval before execution.