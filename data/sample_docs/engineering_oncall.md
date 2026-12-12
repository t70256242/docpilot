# Engineering On-Call Guide

## Rotation

Each product team runs a weekly on-call rotation that hands over every Monday at 10:00 UK time. An on-call shift has one primary and one secondary engineer. Engineers are not scheduled for more than one primary week in any four-week period.

## Compensation

On-call engineers receive a flat stipend of 300 GBP per primary week and 150 GBP per secondary week. If an engineer is paged outside working hours, they may take the same amount of time off in lieu, rounded up to the nearest hour.

## Paging and Response Times

Alerts are routed through PagerDuty. The primary must acknowledge a page within 5 minutes; if not acknowledged, it escalates to the secondary after 10 minutes and to the engineering manager after 20 minutes. P1 alerts require the on-call engineer to start mitigation within 15 minutes of acknowledgement.

## Deployments

Production deploys run through GitHub Actions and are blocked on Fridays after 15:00 UK time and during company-wide freeze periods. Every deploy must pass the automated test suite and the evaluation gate. Rollbacks are performed with the one-click rollback in the deploy dashboard and must be announced in the #deploys channel.

## Service Level Objectives

The public API has an availability SLO of 99.9% measured over 30 days and a latency SLO of 300 ms at the 95th percentile. When the monthly error budget is more than 50% consumed, feature deploys for that service are paused until reliability work brings it back under budget.
