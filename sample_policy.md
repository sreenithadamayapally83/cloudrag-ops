# Enterprise Cloud Security & Data Governance Policy

## 1. Data Retention
All customer transaction logs must be retained in encrypted storage for exactly 7 years to comply with regulatory audit requirements. Temporary staging files in Cloud Storage must be purged within 30 days.

## 2. PII Handling
Personally Identifiable Information (PII) such as SSN, email, and phone numbers must be masked using Microsoft Presidio or equivalent tokenization before entering analytics warehouses like BigQuery.

## 3. Access Control
Only users with the `analyst` or `admin` role may query aggregated risk metrics. Unmasked records are restricted strictly to `admin` users with MFA enabled.