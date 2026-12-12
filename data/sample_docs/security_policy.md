# Northwind Labs Information Security Policy

## Passwords and Authentication

All company accounts must use single sign-on through Okta. Passwords must be at least 14 characters long. Multi-factor authentication is mandatory for every system; hardware security keys (FIDO2) are required for production access and for anyone in Finance.

## Devices

Company laptops must have full-disk encryption enabled and must lock automatically after 5 minutes of inactivity. Operating system security updates must be installed within 7 days of release. Lost or stolen devices must be reported to security@northwind.example within 1 hour.

## Data Classification

Data is classified into four levels: Public, Internal, Confidential and Restricted. Customer personal data is classified as Restricted. Restricted data may only be stored in approved systems located in the EU (eu-west-1 or eu-central-1) and must be encrypted at rest with customer-managed KMS keys.

## Production Access

Engineers do not have standing access to production. Access is granted just-in-time through the Gatekeeper tool for a maximum of 4 hours and requires approval from an on-call peer. All production sessions are recorded and retained for 1 year.

## Incident Response

Security incidents are classified from SEV1 (critical) to SEV4 (low). A SEV1 incident requires an incident commander to be appointed within 15 minutes and the CISO to be notified immediately. Customers affected by a personal-data breach must be notified within 72 hours of the breach being confirmed. A blameless post-mortem must be published within 5 working days of any SEV1 or SEV2 incident.
